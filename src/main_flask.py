"""
Flask Web Application for Interview Session
Supports both text and voice input/output with authentication
"""

from flask import Flask, request, jsonify, render_template, Response, redirect, url_for, flash
from flask_cors import CORS
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
import traceback
import asyncio
import threading
import os
import uuid
import argparse
import time
import logging
import secrets
import hmac
import tempfile
import json
from urllib.parse import urlparse
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict, Optional
from dotenv import load_dotenv

# Your backend imports
from src.utils.speech.text_to_speech import TextToSpeechBase, create_tts_engine
from src.utils.speech.audio_player import AudioPlayerBase, create_audio_player
from src.utils.speech.speech_to_text import create_stt_engine
from src.interview_session.interview_session import InterviewSession
from src.web.user_store import LoginRateLimiter, UserStore, UsernameTakenError
from src.web import gdpr
from markupsafe import Markup

load_dotenv(override=True)

# =============================================================================
# CONFIGURATION
# =============================================================================

SESSION_TIMEOUT_SECONDS = 3600  # 1 hour
START_TIME = time.time()

class AppConfig:
    """Application configuration"""
    def __init__(self):
        self.default_user_id = "web_user"
        self.host = "0.0.0.0"
        self.port = 5000
        self.debug = False
        self.restart = False
        self.max_turns = None
        self.additional_context_path = None

config = AppConfig()

# TTS/STT engines
TTS_PROVIDER = os.getenv('TTS_PROVIDER', 'openai')
TTS_VOICE = os.getenv('TTS_VOICE', 'alloy')
tts_engine: TextToSpeechBase = create_tts_engine(provider=TTS_PROVIDER, voice=TTS_VOICE)
# The web server receives recordings from the browser: no microphone needed.
STT_PROVIDER = os.getenv('STT_PROVIDER', 'openai')
stt_engine = create_stt_engine(require_microphone=False, provider=STT_PROVIDER)

# =============================================================================
# FLASK APP SETUP
# =============================================================================

app = Flask(__name__,
            static_folder='web/static',
            template_folder='web/templates')

# -- Security settings -------------------------------------------------------
# Production is detected on Cloud Run (K_SERVICE) or with SPARKME_ENV=production.
IS_PRODUCTION = bool(os.getenv('K_SERVICE')) or \
    os.getenv('SPARKME_ENV', '').lower() == 'production'

def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ('1', 'true', 'yes', 'on')

_secret_key = os.getenv('FLASK_SECRET_KEY')
if not _secret_key:
    if IS_PRODUCTION:
        # A random key per process logs everyone out on each restart and
        # breaks logins as soon as there is more than one instance.
        raise RuntimeError("FLASK_SECRET_KEY must be set in production")
    print("[Security] FLASK_SECRET_KEY not set: using a temporary key (development only)")
    _secret_key = secrets.token_hex(32)
app.secret_key = _secret_key

app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=_env_flag('SESSION_COOKIE_SECURE', IS_PRODUCTION),
    REMEMBER_COOKIE_HTTPONLY=True,
    REMEMBER_COOKIE_SAMESITE='Lax',
    REMEMBER_COOKIE_SECURE=_env_flag('SESSION_COOKIE_SECURE', IS_PRODUCTION),
    # Voice uploads are short clips; refuse anything larger.
    MAX_CONTENT_LENGTH=int(os.getenv('MAX_UPLOAD_MB', '25')) * 1024 * 1024,
)

# The web pages are served by this app (same origin), so cross-origin access
# is off by default. List extra origins in ALLOWED_ORIGINS (comma-separated).
ALLOWED_ORIGINS = [o.strip() for o in os.getenv('ALLOWED_ORIGINS', '').split(',') if o.strip()]
if ALLOWED_ORIGINS:
    CORS(app, origins=ALLOWED_ORIGINS, supports_credentials=True)

# Internal debugging endpoints are disabled unless explicitly enabled.
ENABLE_DEBUG_ROUTES = _env_flag('ENABLE_DEBUG_ROUTES', False)

@app.after_request
def _set_security_headers(response):
    response.headers.setdefault('X-Content-Type-Options', 'nosniff')
    response.headers.setdefault('X-Frame-Options', 'DENY')
    response.headers.setdefault('Referrer-Policy', 'same-origin')
    # The voice interview needs the microphone of this site only.
    response.headers.setdefault('Permissions-Policy', 'microphone=(self), camera=(), geolocation=()')
    if app.config['SESSION_COOKIE_SECURE']:
        response.headers.setdefault('Strict-Transport-Security', 'max-age=31536000; includeSubDomains')
    return response

# =============================================================================
# AUTHENTICATION SETUP
# =============================================================================

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to access the interview.'

# Former JSON user file, imported once into the database if present.
LEGACY_USERS_FILE = os.path.join(os.getenv('DATA_DIR', 'data'), 'users.json')
MIN_PASSWORD_LENGTH = int(os.getenv('MIN_PASSWORD_LENGTH', '8'))
# When set, registration requires this invitation code.
REGISTRATION_INVITE_CODE = os.getenv('REGISTRATION_INVITE_CODE', '')

user_store = UserStore()
_imported = user_store.import_legacy_json(LEGACY_USERS_FILE)
if _imported:
    print(f"[Auth] Imported {_imported} account(s) from {LEGACY_USERS_FILE}")
login_rate_limiter = LoginRateLimiter(
    max_failures=int(os.getenv('LOGIN_MAX_FAILURES', '5')),
    window_seconds=float(os.getenv('LOGIN_LOCKOUT_SECONDS', '900')),
)

class User(UserMixin):
    def __init__(self, user_id, username):
        self.id = user_id
        self.username = username

@login_manager.user_loader
def load_user(user_id):
    account = user_store.get(user_id)
    if account:
        return User(account.id, account.username)
    return None

def _safe_next_url(target: Optional[str]) -> Optional[str]:
    """Only follow redirects to paths on this site."""
    if not target:
        return None
    parsed = urlparse(target)
    if parsed.scheme or parsed.netloc or not target.startswith('/') or target.startswith('//'):
        return None
    return target


# =============================================================================
# LOGGING SETUP
# =============================================================================

if not app.debug:
    os.makedirs('logs', exist_ok=True)
    file_handler = RotatingFileHandler(
        'logs/flask_app.log',
        maxBytes=10485760,  # 10MB
        backupCount=10
    )
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
    ))
    file_handler.setLevel(logging.INFO)
    app.logger.addHandler(file_handler)
    app.logger.setLevel(logging.INFO)
    app.logger.info('Interview application startup')

# =============================================================================
# ASYNC EVENT LOOP MANAGEMENT
# =============================================================================

loop = asyncio.new_event_loop()

def start_background_loop(loop):
    """Run async event loop in background thread."""
    asyncio.set_event_loop(loop)
    loop.run_forever()

threading.Thread(target=start_background_loop, args=(loop,), daemon=True).start()

def run_async_task(coro):
    """Submit coroutine to background loop."""
    return asyncio.run_coroutine_threadsafe(coro, loop)

# =============================================================================
# SESSION MANAGEMENT
# =============================================================================

class SessionWrapper:
    def __init__(self, session_token: str, interview_session: InterviewSession,
                 user_id: str):
        self.session_token = session_token
        self.interview_session = interview_session
        self.user_id = user_id
        self.created_at = time.time()

active_sessions: Dict[str, SessionWrapper] = {}
last_messages_by_session: Dict[str, Dict[str, str]] = {}
session_audio_cache: Dict[str, Dict[str, object]] = {}

def create_interview_session(user_id: str) -> tuple[InterviewSession, str]:
    """Create interview session with authenticated user_id"""
    session_token = str(uuid.uuid4())
    
    interview_session = InterviewSession(
        interaction_mode='api',
        user_config={
            "user_id": user_id,
            "enable_voice": False,
            "restart": config.restart
        },
        interview_config={
            "enable_voice": False,
            "interview_description": os.getenv(
                'INTERVIEW_DESCRIPTION', 
                "Understanding the impact of AI in the workforce"
            ),
            "interview_plan_path": os.getenv('INTERVIEW_PLAN_PATH'),
            "interview_evaluation": os.getenv('COMPLETION_METRIC'),
            "additional_context_path": config.additional_context_path,
            "initial_user_portrait_path": os.getenv('USER_PORTRAIT_PATH'),
        },
        max_turns=config.max_turns
    )
    
    wrapper = SessionWrapper(
        session_token=session_token,
        interview_session=interview_session,
        user_id=user_id,
    )
    active_sessions[session_token] = wrapper
    
    session_loop = asyncio.new_event_loop()
    def _start_loop(l):
        asyncio.set_event_loop(l)
        l.run_forever()
    t = threading.Thread(target=_start_loop, args=(session_loop,), daemon=True)
    t.start()

    wrapper.loop = session_loop
    wrapper.loop_thread = t
    asyncio.run_coroutine_threadsafe(interview_session.run(), session_loop)
    
    return interview_session, session_token

def _owned_by_current_user(wrapper: Optional[SessionWrapper]) -> Optional[SessionWrapper]:
    """Return the session only if it belongs to the logged-in user.

    Without this check, any logged-in participant holding another
    participant's session token could read or write their interview.
    """
    if wrapper is None:
        return None
    if not getattr(current_user, 'is_authenticated', False):
        return None
    if wrapper.user_id != current_user.id:
        app.logger.warning("Refused access to a session owned by another user")
        return None
    return wrapper

def get_session(session_token: str) -> Optional[InterviewSession]:
    wrapper = get_session_wrapper(session_token)
    return wrapper.interview_session if wrapper is not None else None

def get_session_wrapper(session_token: str) -> Optional[SessionWrapper]:
    """Look up a session of the current user (request context only)."""
    return _owned_by_current_user(active_sessions.get(session_token))

# =============================================================================
# AUTHENTICATION ROUTES (NO @login_required)
# =============================================================================

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page"""
    if current_user.is_authenticated:
        return redirect(url_for('index'))  # Changed: redirect to index with instructions
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        
        limiter_key = f"{request.remote_addr}|{username.lower()}"
        if login_rate_limiter.is_blocked(limiter_key):
            flash('Too many failed attempts. Please try again later.', 'error')
            return render_template('login.html'), 429

        account = user_store.authenticate(username, password)
        if account:
            login_rate_limiter.reset(limiter_key)
            login_user(User(account.id, account.username))
            app.logger.info(f"User logged in: {account.id}")

            next_page = _safe_next_url(request.args.get('next'))
            return redirect(next_page or url_for('index'))
        else:
            login_rate_limiter.record_failure(limiter_key)
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    """Registration page"""
    if current_user.is_authenticated:
        return redirect(url_for('index'))  # Changed: redirect to index with instructions
    
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        
        form = dict(invite_required=bool(REGISTRATION_INVITE_CODE),
                    min_password_length=MIN_PASSWORD_LENGTH)

        if REGISTRATION_INVITE_CODE and not hmac.compare_digest(
                request.form.get('invite_code', '').strip().encode(),
                REGISTRATION_INVITE_CODE.encode()):
            flash('Invalid invitation code', 'error')
            return render_template('register.html', **form)

        if not username or not password:
            flash('Username and password are required', 'error')
            return render_template('register.html', **form)

        if len(username) > 150:
            flash('Username is too long', 'error')
            return render_template('register.html', **form)

        if len(password) < MIN_PASSWORD_LENGTH:
            flash(f'Password must be at least {MIN_PASSWORD_LENGTH} characters', 'error')
            return render_template('register.html', **form)

        try:
            account = user_store.create(username, password)
        except UsernameTakenError:
            flash('Username already exists', 'error')
            return render_template('register.html', **form)

        # Create user directories
        os.makedirs(os.path.join(os.getenv('LOGS_DIR', 'logs'), account.id), exist_ok=True)
        os.makedirs(os.path.join(os.getenv('DATA_DIR', 'data'), account.id), exist_ok=True)

        app.logger.info(f"New user registered: {account.id}")
        flash('Registration successful! Please login.', 'success')
        return redirect(url_for('login'))

    return render_template('register.html',
                           invite_required=bool(REGISTRATION_INVITE_CODE),
                           min_password_length=MIN_PASSWORD_LENGTH)

@app.route('/logout')
@login_required
def logout():
    """Logout"""
    username = current_user.username
    logout_user()
    app.logger.info(f"User logged out: {username}")
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

# =============================================================================
# PAGE ROUTES - PROTECTED (REQUIRE LOGIN)
# =============================================================================

# =============================================================================
# GDPR: CONSENT, ACCESS, ERASURE, RETENTION
# =============================================================================

CONSENT_VERSION = os.getenv('CONSENT_VERSION', gdpr.CONSENT_VERSION_DEFAULT)
CONSENT_TEXT_PATH = os.getenv('CONSENT_TEXT_PATH', 'data/configs/consent_notice.html')
CONSENT_LANG = os.getenv('CONSENT_LANG', 'en')
STUDY_CONTACT = os.getenv('STUDY_CONTACT', '')
DATA_RETENTION_DAYS = float(os.getenv('DATA_RETENTION_DAYS', '0') or 0)
if IS_PRODUCTION and not DATA_RETENTION_DAYS:
    print("[GDPR] Warning: DATA_RETENTION_DAYS is not set, data is kept indefinitely")

def _consent_notice_html() -> Markup:
    # Written by the study team (trusted operator content), not by participants.
    try:
        with open(CONSENT_TEXT_PATH, 'r', encoding='utf-8') as f:
            return Markup(f.read())
    except OSError:
        return Markup('<p>The information notice is missing: set CONSENT_TEXT_PATH.</p>')

def has_consented(user_id: str) -> bool:
    return user_store.consent_accepted_at(user_id, CONSENT_VERSION) is not None

def consent_required(view):
    """Interview pages and APIs are only reachable after consent."""
    from functools import wraps

    @wraps(view)
    def wrapper(*args, **kwargs):
        if not has_consented(current_user.id):
            if request.path.startswith('/api/'):
                return jsonify({'success': False, 'error': 'Consent required',
                                'consent_url': url_for('consent')}), 403
            return redirect(url_for('consent'))
        return view(*args, **kwargs)
    return wrapper

@app.route('/consent', methods=['GET', 'POST'])
@login_required
def consent():
    if request.method == 'POST':
        if request.form.get('accept') != 'yes':
            flash('Please tick the box to agree, or log out.', 'error')
        else:
            user_store.record_consent(current_user.id, CONSENT_VERSION)
            app.logger.info(f"Consent {CONSENT_VERSION} recorded for {current_user.id}")
            return redirect(url_for('index'))
    return render_template('consent.html', notice_html=_consent_notice_html(),
                           consent_version=CONSENT_VERSION, lang=CONSENT_LANG)

@app.route('/my-data')
@login_required
def my_data():
    accepted = user_store.consent_accepted_at(current_user.id, CONSENT_VERSION)
    return render_template(
        'my_data.html', username=current_user.username,
        consent_date=time.strftime('%Y-%m-%d', time.localtime(accepted)) if accepted else None,
        retention_days=int(DATA_RETENTION_DAYS) if DATA_RETENTION_DAYS else None,
        contact=STUDY_CONTACT)

@app.route('/api/my-data/export')
@login_required
def export_my_data():
    user_id = current_user.id
    account = {
        'user_id': user_id,
        'username': current_user.username,
        'created_at': user_store.created_at(user_id),
        'consent_version': CONSENT_VERSION,
        'consent_accepted_at': user_store.consent_accepted_at(user_id, CONSENT_VERSION),
    }
    archive = gdpr.export_user_data(user_id, account)
    app.logger.info(f"Data export for {user_id}")
    return Response(archive, mimetype='application/zip', headers={
        'Content-Disposition': 'attachment; filename="my-interview-data.zip"'})

def _end_and_discard_sessions(user_id: str) -> list:
    """Stop the user's interviews and make sure they write nothing more."""
    stopped = []
    for token, wrapper in list(active_sessions.items()):
        if wrapper.user_id != user_id:
            continue
        session = wrapper.interview_session
        session.discard_data = True
        try:
            session.end_session()
        except Exception as e:  # never block an erasure request
            app.logger.warning(f"Could not end session during erasure: {e}")
        active_sessions.pop(token, None)
        last_messages_by_session.pop(token, None)
        session_audio_cache.pop(token, None)
        stopped.append(session)
    return stopped

def _erase_after_sessions_stop(user_id: str, sessions: list, timeout: float = 120.0):
    """Background tasks of a stopping interview may still flush files:
    erase again once they are done."""
    def _wait_and_erase():
        deadline = time.time() + timeout
        while time.time() < deadline and not all(
                getattr(s, 'session_completed', True) for s in sessions):
            time.sleep(1)
        gdpr.delete_user_files(user_id)
    threading.Thread(target=_wait_and_erase, daemon=True, name="GdprErase").start()

@app.route('/api/my-data/delete', methods=['POST'])
@login_required
def delete_my_data():
    if request.form.get('confirm') != 'yes' and not (request.is_json and request.json.get('confirm') == 'yes'):
        return jsonify({'success': False, 'error': 'Confirmation required'}), 400
    user_id = current_user.id
    sessions = _end_and_discard_sessions(user_id)
    gdpr.delete_user_files(user_id)
    user_store.delete(user_id)
    if sessions:
        _erase_after_sessions_stop(user_id, sessions)
    logout_user()
    app.logger.info(f"Account and data erased for {user_id}")
    flash('Your account and your data have been erased.', 'success')
    return redirect(url_for('login'))

def purge_expired_data():
    if not DATA_RETENTION_DAYS:
        return []
    active = {w.user_id for w in active_sessions.values()}
    purged = gdpr.purge_expired(user_store, DATA_RETENTION_DAYS, active_user_ids=active)
    if purged:
        app.logger.info(f"[GDPR] Retention: erased {len(purged)} inactive account(s)")
    return purged

@app.route('/')
@login_required  # MUST BE LOGGED IN TO SEE INSTRUCTIONS
@consent_required
def index():
    """Landing page with instructions - shown after login"""
    return render_template('index.html', username=current_user.username)

@app.route('/chat')
@login_required  # MUST BE LOGGED IN
@consent_required
def unified_chat():
    """Unified chat interface"""
    return render_template('chat.html', username=current_user.username)

# =============================================================================
# API ENDPOINTS - PROTECTED (REQUIRE LOGIN)
# All endpoints that handle interview data need @login_required
# =============================================================================

@app.route('/api/start-session', methods=['POST'])
@login_required  # PROTECTED
@consent_required
def start_session():
    """Initialize a new interview session using authenticated user's ID"""
    user_id = current_user.id
    
    # DEBUG: Log every request
    call_stack = ''.join(traceback.format_stack()[-3:-1])
    app.logger.info(f"[DEBUG] start-session called by user {current_user.username}")
    print(f"[DEBUG] start-session request from {current_user.username} (user_id: {user_id})")
    
    # Check if user already has an active session
    for token, wrapper in active_sessions.items():
        if wrapper.user_id == user_id:
            # Return existing session instead of creating duplicate
            app.logger.info(f"Returning existing session {token} for user {current_user.username}")
            print(f"[Session] Reusing existing session {token} for {current_user.username}")
            return jsonify({
                'success': True,
                'session_token': token,
                'session_id': wrapper.interview_session.session_id,
                'user_id': user_id,
                'username': current_user.username,
                'message': 'Using existing session',
                'was_existing': True
            })
    
    # Create new session only if none exists
    interview_session, session_token = create_interview_session(user_id=user_id)

    app.logger.info(f"Session created: {session_token} | User: {current_user.username} ({user_id})")
    print(f"[Session] Created NEW session {session_token} for user {current_user.username}")

    return jsonify({
        'success': True,
        'session_token': session_token,
        'session_id': interview_session.session_id,
        'user_id': user_id,
        'username': current_user.username,
        'message': 'Session started successfully',
        'was_existing': False
    })

@app.route('/api/send-message', methods=['POST'])
@login_required  # PROTECTED
@consent_required
def send_message():
    """Send a text message to the interview session"""
    data = request.json
    session_token = data.get('session_token')
    user_message = data.get('message')

    session = get_session(session_token)
    if not session:
        return jsonify({
            'success': False,
            'error': 'Invalid or expired session'
        }), 400

    if not session.session_in_progress:
        return jsonify({
            'success': False,
            'error': 'Session has ended',
            'session_completed': True
        }), 400

    wrapper = get_session_wrapper(session_token)
    if wrapper and hasattr(wrapper, 'loop'):
        wrapper.loop.call_soon_threadsafe(wrapper.interview_session.user.add_user_message, user_message)
    else:
        session.user.add_user_message(user_message)

    bot_reply = wait_for_agent_response(session)

    return jsonify({
        'success': True,
        'message': 'Message sent successfully'
    })

@app.route('/api/send-voice', methods=['POST'])
@login_required  # PROTECTED
@consent_required
def send_voice():
    """Send a voice message to the interview session"""
    session_token = request.form.get('session_token')
    audio_file = request.files.get('audio')

    if not audio_file:
        return jsonify({
            'success': False,
            'error': 'No audio file provided'
        }), 400

    session = get_session(session_token)
    if not session:
        return jsonify({
            'success': False,
            'error': 'Invalid or expired session'
        }), 400

    # Check if STT is available
    if stt_engine is None:
        return jsonify({
            'success': False,
            'error': 'Voice input is not enabled on this server'
        }), 503

    temp_audio_path = save_audio_upload(audio_file)

    try:
        transcribed_text = transcribe_audio_to_text(temp_audio_path)

        wrapper = get_session_wrapper(session_token)
        if wrapper and hasattr(wrapper, 'loop'):
            wrapper.loop.call_soon_threadsafe(wrapper.interview_session.user.add_user_message, transcribed_text)
        else:
            session.user.add_user_message(transcribed_text)

        return jsonify({
            'success': True,
            'transcribed_text': transcribed_text,
            'message': 'Voice message processed successfully'
        })
    finally:
        if temp_audio_path.exists():
            temp_audio_path.unlink()

@app.route('/api/get-messages', methods=['GET'])
@login_required  # PROTECTED
def get_messages():
    """Get new messages from the session (polling endpoint)"""
    session_token = request.args.get('session_token')

    session = get_session(session_token)
    if not session:
        return jsonify({
            'success': False,
            'error': 'Invalid or expired session'
        }), 400

    messages = []
    if session.user:
        if hasattr(session.user, 'get_new_messages'):
            messages = session.user.get_new_messages() or []
        elif hasattr(session.user, '_message_buffer'):
            lock = getattr(session.user, '_lock', None)
            if lock:
                with lock:
                    messages = list(getattr(session.user, '_message_buffer', []))
            else:
                messages = list(getattr(session.user, '_message_buffer', []))
        elif hasattr(session.user, 'get_and_clear_messages'):
            messages = session.user.get_and_clear_messages() or []

    is_session_done = session.session_completed
    
    if not is_session_done:
        current_turns = getattr(session, 'turns', 0)
        max_turns = getattr(session, 'max_turns', float('inf'))
        if current_turns is not None and max_turns is not None and current_turns >= max_turns:
            is_session_done = True
        elif not session.session_in_progress and len(session.chat_history) > 0:
            is_session_done = True

    if is_session_done:
        end_msg_id = f"system_end_{session_token}"
        if not any(m.get('id') == end_msg_id for m in messages):
            messages.append({
                'id': end_msg_id,
                'role': 'Interviewer',
                'content': "Session has been completed! Thank you for your participation in our interview! Your responses have been recorded!",
                'timestamp': time.time()
            })

    return jsonify({
        'success': True,
        'messages': messages,
        'session_active': session.session_in_progress,
        'session_completed': is_session_done
    })

@app.route('/api/acknowledge-messages', methods=['POST'])
@login_required  # PROTECTED
def acknowledge_messages():
    """Mark messages as acknowledged by the client"""
    data = request.json
    session_token = data.get('session_token')
    message_ids = data.get('message_ids', [])

    session = get_session(session_token)
    if not session:
        return jsonify({
            'success': False,
            'error': 'Invalid or expired session'
        }), 400

    if session.user and hasattr(session.user, '_message_buffer'):
        lock = getattr(session.user, '_lock', None)
        if lock:
            with lock:
                buffer = getattr(session.user, '_message_buffer', [])
                session.user._message_buffer = [
                    m for m in buffer 
                    if m.get('id') not in message_ids
                ]
        
    return jsonify({'success': True})

@app.route('/api/get-voice-response', methods=['GET'])
@login_required  # PROTECTED
def get_voice_response():
    """Get the latest interviewer message as voice audio"""
    session_token = request.args.get('session_token')
    message_id = request.args.get('message_id')

    session = get_session(session_token)
    if not session:
        return jsonify({
            'success': False,
            'error': 'Invalid or expired session'
        }), 400

    if not message_id:
        return jsonify({
            'success': False,
            'error': 'message_id required'
        }), 400

    target_msg = None
    for m in session.chat_history:
        if hasattr(m, 'id') and m.id == message_id:
            target_msg = m
            break
    
    if not target_msg:
        return jsonify({
            'success': False,
            'error': 'Message not found'
        }), 404

    cache = session_audio_cache.setdefault(session_token, {})
    entry = cache.get(message_id)

    # Check cache entry status
    if isinstance(entry, dict):
        # New format: {'status': 'pending'|'ready'|'failed', 'data': bytes|None, 'error': str|None}
        status = entry.get('status')
        if status == 'ready' and entry.get('data'):
            return Response(entry['data'], mimetype='audio/mpeg')
        elif status == 'failed':
            return jsonify({
                'success': False,
                'error': f"TTS generation failed: {entry.get('error', 'Unknown error')}"
            }), 500
        elif status == 'pending':
            return ('', 202)  # Still generating
    elif isinstance(entry, (bytes, bytearray)):
        # Legacy format support
        return Response(entry, mimetype='audio/mpeg')
    elif entry == 'pending':
        # Legacy format support
        return ('', 202)

    # No cache entry exists - start generation
    cache[message_id] = {'status': 'pending', 'data': None, 'error': None, 'timestamp': time.time()}
    wrapper = get_session_wrapper(session_token)

    if not wrapper or not hasattr(wrapper, 'loop'):
        cache[message_id] = {
            'status': 'failed',
            'data': None,
            'error': 'Session loop not available'
        }
        return jsonify({
            'success': False,
            'error': 'Session not properly initialized'
        }), 500

    async def _synth_and_cache():
        try:
            text = target_msg.content
            app.logger.info(f"Starting TTS generation for message {message_id}")

            def _blocking_tts():
                out_path = Path(f"temp_speech_{uuid.uuid4().hex}.mp3")
                try:
                    tts_engine.text_to_speech(text=text, output_path=str(out_path))
                    data = out_path.read_bytes()
                    app.logger.info(f"TTS generated {len(data)} bytes for message {message_id}")
                    return data
                finally:
                    if out_path.exists():
                        out_path.unlink(missing_ok=True)

            audio_bytes = await wrapper.loop.run_in_executor(None, _blocking_tts)

            # Update cache with success
            cache[message_id] = {
                'status': 'ready',
                'data': audio_bytes,
                'error': None,
                'timestamp': time.time()
            }
            app.logger.info(f"TTS cached successfully for message {message_id}")

        except Exception as e:
            error_msg = str(e)
            app.logger.error(f"TTS error for message {message_id}: {error_msg}", exc_info=True)

            # Update cache with failure
            cache[message_id] = {
                'status': 'failed',
                'data': None,
                'error': error_msg,
                'timestamp': time.time()
            }

    # Schedule async TTS generation
    future = asyncio.run_coroutine_threadsafe(_synth_and_cache(), wrapper.loop)

    # Log if scheduling failed
    try:
        future.result(timeout=0.1)  # Quick check if it errored immediately
    except Exception:
        pass  # Will complete async

    return ('', 202)  # Tell client to poll again

@app.route('/api/end-session', methods=['POST'])
@login_required  # PROTECTED
def end_session():
    """End the interview session - background tasks will complete gracefully"""
    data = request.json
    session_token = data.get('session_token')

    wrapper = get_session_wrapper(session_token)
    if not wrapper:
        return jsonify({
            'success': False,
            'error': 'Invalid or expired session'
        }), 400

    session = wrapper.interview_session

    # End the session (marks as not in progress, stops new tasks)
    session.end_session()

    app.logger.info(f"Session {session_token} ended by user, background tasks will complete")

    # Don't remove from active_sessions yet - let background tasks complete
    # They'll be cleaned up when session.run() completes or by timeout cleanup

    return jsonify({
        'success': True,
        'message': 'Session ending, background tasks will complete shortly',
        'session_id': session.session_id,
        'user_id': session.user_id
    })

@app.route('/api/session-status', methods=['GET'])
@login_required  # PROTECTED
def session_status():
    """Get current session status including background task progress"""
    session_token = request.args.get('session_token')

    wrapper = get_session_wrapper(session_token)
    if not wrapper:
        return jsonify({
            'success': False,
            'error': 'Invalid or expired session'
        }), 400

    session = wrapper.interview_session

    # Get background task count if available
    background_tasks_count = 0
    if hasattr(session, '_background_tasks'):
        try:
            import asyncio
            # Try to get count safely
            if hasattr(session, '_background_tasks_lock'):
                # Can't acquire lock in sync context, just get len
                background_tasks_count = len(session._background_tasks)
        except:
            background_tasks_count = 0

    return jsonify({
        'success': True,
        'session_active': session.session_in_progress,
        'session_completed': session.session_completed,
        'background_tasks_remaining': background_tasks_count,
        'message_count': len(session.chat_history),
        'session_id': session.session_id,
        'user_id': session.user_id
    })

@app.route('/api/debug-session', methods=['GET'])
@login_required  # PROTECTED
def debug_session():
    """Development-only: return session internals"""
    if not ENABLE_DEBUG_ROUTES:
        return jsonify({'success': False, 'error': 'Not found'}), 404
    session_token = request.args.get('session_token')
    if not session_token:
        return jsonify({'success': False, 'error': 'session_token required'}), 400

    wrapper = get_session_wrapper(session_token)
    if not wrapper:
        return jsonify({'success': False, 'error': 'Invalid or expired session'}), 400

    session = wrapper.interview_session

    last_msgs = []
    for m in session.chat_history[-20:]:
        last_msgs.append({
            'id': getattr(m, 'id', None),
            'role': getattr(m, 'role', None),
            'content': getattr(m, 'content', None),
            'timestamp': getattr(m, 'timestamp', None).isoformat() if getattr(m, 'timestamp', None) else None,
        })

    user_buffer = []
    user = session.user
    if hasattr(user, '_message_buffer'):
        try:
            lock = getattr(user, '_lock', None)
            if lock:
                lock.acquire()
            user_buffer = list(getattr(user, '_message_buffer', []))
        finally:
            if lock:
                lock.release()

    return jsonify({
        'success': True,
        'session_id': session.session_id,
        'session_active': session.session_in_progress,
        'session_completed': session.session_completed,
        'message_count': len(session.chat_history),
        'chat_history': last_msgs,
        'user_buffer': user_buffer,
        'active_sessions_count': len(active_sessions)
    })

@app.route('/process_audio', methods=['POST'])
@login_required  # PROTECTED
@consent_required
def process_audio():
    """Compatibility route for older speech_chat.html template"""
    session_token = request.form.get('session_token')
    audio_file = request.files.get('audio')

    if not audio_file:
        return jsonify({'success': False, 'error': 'No audio file provided'}), 400

    if stt_engine is None:
        return jsonify({'success': False, 'error': 'Voice input is not enabled on this server'}), 503

    user_id = current_user.id
    
    if not session_token:
        interview_session, session_token = create_interview_session(user_id=user_id)
    else:
        interview_session = get_session(session_token)
        if not interview_session:
            interview_session, session_token = create_interview_session(user_id=user_id)

    temp_audio_path = save_audio_upload(audio_file)

    try:
        transcribed_text = transcribe_audio_to_text(temp_audio_path)
        wrapper = get_session_wrapper(session_token)
        if wrapper and hasattr(wrapper, 'loop'):
            wrapper.loop.call_soon_threadsafe(
                wrapper.interview_session.user.add_user_message, 
                transcribed_text
            )
        else:
            interview_session.user.add_user_message(transcribed_text)

        bot_reply = wait_for_agent_response(interview_session, timeout=15.0)
        
        last_messages_by_session[session_token] = {
            'user_message': transcribed_text,
            'bot_reply': bot_reply or ''
        }

        if bot_reply:
            out_path = Path(f"temp_speech_{uuid.uuid4().hex}.mp3")
            generate_speech_from_text(bot_reply, out_path)
            audio_bytes = out_path.read_bytes()
            out_path.unlink(missing_ok=True)
            return Response(audio_bytes, mimetype='audio/mpeg')

        return jsonify({
            'success': True, 
            'user_message': transcribed_text, 
            'bot_reply': bot_reply
        }), 200

    finally:
        if temp_audio_path.exists():
            temp_audio_path.unlink()

@app.route('/get_last_messages', methods=['GET'])
@login_required  # PROTECTED
def get_last_messages():
    """Get last messages for session"""
    session_token = request.args.get('session_token')
    if not session_token:
        return jsonify({'success': False, 'error': 'session_token required'}), 400

    if get_session_wrapper(session_token) is None:
        return jsonify({'success': False, 'error': 'Invalid or expired session'}), 400

    msgs = last_messages_by_session.get(session_token, {})
    return jsonify({
        'success': True,
        'user_message': msgs.get('user_message', ''),
        'bot_reply': msgs.get('bot_reply', '')
    })

# =============================================================================
# HEALTH CHECK - NOT PROTECTED (for monitoring)
# =============================================================================

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint - no login required for monitoring"""
    current_time = time.time()
    session_ages = []
    for wrapper in active_sessions.values():
        age_minutes = (current_time - wrapper.created_at) / 60
        session_ages.append(age_minutes)
    
    avg_age = sum(session_ages) / len(session_ages) if session_ages else 0
    
    return jsonify({
        'status': 'healthy',
        'active_sessions': len(active_sessions),
        'avg_session_age_minutes': round(avg_age, 2),
        'tts_provider': TTS_PROVIDER,
        'tts_voice': TTS_VOICE,
        'uptime_seconds': round(current_time - START_TIME, 2)
    })

# =============================================================================
# VOICE PROCESSING UTILITIES
# =============================================================================

def generate_speech_from_text(text: str, output_path: Path) -> Path:
    """Generate speech audio from text using TTS"""
    global tts_engine
    if tts_engine is None:
        raise NotImplementedError("TTS engine is not configured")
    os.makedirs(os.path.dirname(str(output_path)) or '.', exist_ok=True)
    result_path = tts_engine.text_to_speech(text=text, output_path=str(output_path))
    return Path(result_path)

_AUDIO_SUFFIXES = {
    'audio/webm': '.webm', 'video/webm': '.webm',
    'audio/ogg': '.ogg', 'audio/mp4': '.mp4', 'audio/x-m4a': '.m4a',
    'audio/mpeg': '.mp3', 'audio/wav': '.wav', 'audio/x-wav': '.wav',
}

def save_audio_upload(audio_file) -> Path:
    """Save a browser recording in the temp dir with an extension that
    matches its real format (browsers record WebM/Opus or MP4/AAC, not WAV)."""
    mimetype = (audio_file.mimetype or '').split(';')[0].strip().lower()
    suffix = _AUDIO_SUFFIXES.get(mimetype, '.webm')
    path = Path(tempfile.gettempdir()) / f"sparkme_audio_{uuid.uuid4().hex}{suffix}"
    audio_file.save(path)
    return path

def transcribe_audio_to_text(audio_path: Path) -> str:
    """Transcribe audio file to text using speech recognition"""
    global stt_engine
    return stt_engine.transcribe(str(audio_path))

def wait_for_agent_response(session, timeout: float = 60.0, poll_interval: float = 0.5):
    """Wait for the Interviewer/Agent to produce an output"""
    start_time = None
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            start_time = None
        else:
            start_time = loop.time()
    except Exception:
        start_time = None

    elapsed = 0.0
    import time as _time

    while elapsed < timeout:
        try:
            msgs = []
            if hasattr(session.user, 'get_and_clear_messages'):
                msgs = session.user.get_and_clear_messages() or []
            interviewer_msgs = [m for m in msgs if m.get('role') == 'Interviewer']
            if interviewer_msgs:
                return interviewer_msgs[-1].get('content')
        except Exception:
            pass
        _time.sleep(poll_interval)
        elapsed += poll_interval
    return None

# =============================================================================
# SESSION CLEANUP
# =============================================================================

def cleanup_old_sessions():
    """Remove sessions older than timeout threshold and clean stale audio cache"""
    current_time = time.time()
    to_remove = []

    for token, wrapper in list(active_sessions.items()):
        age = current_time - wrapper.created_at
        if age > SESSION_TIMEOUT_SECONDS:
            to_remove.append(token)
            session_audio_cache.pop(token, None)
            last_messages_by_session.pop(token, None)

    for token in to_remove:
        wrapper = active_sessions.pop(token, None)
        if wrapper:
            print(f"[Cleanup] Removed session {token} (age: {age/60:.1f}min, user: {wrapper.user_id})")

    if to_remove:
        print(f"[Cleanup] Removed {len(to_remove)} old sessions. Active: {len(active_sessions)}")

    # Clean up stale pending audio cache entries (older than 5 minutes)
    audio_cleaned = 0
    for session_token, cache in list(session_audio_cache.items()):
        for message_id, entry in list(cache.items()):
            if isinstance(entry, dict):
                entry_age = current_time - entry.get('timestamp', current_time)
                # Remove pending entries older than 5 minutes (likely failed)
                if entry.get('status') == 'pending' and entry_age > 300:
                    cache.pop(message_id, None)
                    audio_cleaned += 1
                # Remove failed entries older than 1 hour
                elif entry.get('status') == 'failed' and entry_age > 3600:
                    cache.pop(message_id, None)
                    audio_cleaned += 1

    if audio_cleaned > 0:
        print(f"[Cleanup] Removed {audio_cleaned} stale audio cache entries")

_cleanup_started = False
_cleanup_lock = threading.Lock()

def start_cleanup_thread():
    """Start background thread for session cleanup (once per process)"""
    global _cleanup_started
    with _cleanup_lock:
        if _cleanup_started:
            return
        _cleanup_started = True

    def cleanup_loop():
        while True:
            time.sleep(300)  # Every 5 minutes
            try:
                cleanup_old_sessions()
            except Exception as e:
                print(f"[Cleanup] Error: {e}")
            try:
                purge_expired_data()
            except Exception as e:
                print(f"[GDPR] Retention purge error: {e}")
    
    t = threading.Thread(target=cleanup_loop, daemon=True, name="SessionCleanup")
    t.start()
    print("[Cleanup] Started session cleanup thread")

# Under gunicorn the __main__ block below never runs: start the cleanup
# (session timeouts and GDPR retention purge) when the module is imported.
if __name__ != '__main__' and not os.getenv('PYTEST_CURRENT_TEST') and \
        os.getenv('SPARKME_DISABLE_BACKGROUND', '').lower() not in ('1', 'true'):
    start_cleanup_thread()

# =============================================================================
# MAIN
# =============================================================================

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description='Flask Interview Session Web Application'
    )
    parser.add_argument('--user-id', type=str, help='Default user ID')
    parser.add_argument('--port', type=int, default=5000)
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--additional_context_path', default=None)
    parser.add_argument('--restart', action='store_true', default=False)
    parser.add_argument('--max_turns', type=int, default=None)
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_arguments()

    if args.restart and args.user_id:
        os.system(f"rm -rf {os.getenv('LOGS_DIR')}/{args.user_id}")
        os.system(f"rm -rf {os.getenv('DATA_DIR')}/{args.user_id}")
        print(f"Cleared data for user {args.user_id}")
    
    config.default_user_id = args.user_id if args.user_id else "web_guest"
    config.host = args.host
    config.port = args.port
    config.debug = args.debug
    config.restart = args.restart
    config.max_turns = args.max_turns
    config.additional_context_path = args.additional_context_path
    
    start_cleanup_thread()
    
    print("\n" + "="*70)
    print("Flask Interview Session Server - Multi-User Mode")
    print("="*70)
    print(f"🌐 Host:              {config.host}")
    print(f"🔌 Port:              {config.port}")
    print(f"🐛 Debug:             {config.debug}")
    print(f"🔐 Authentication:    Enabled")
    print(f"🧹 Session Cleanup:   Every 5 minutes (timeout: {SESSION_TIMEOUT_SECONDS/60:.0f} min)")
    print(f"🗣️  TTS Provider:      {TTS_PROVIDER} ({TTS_VOICE})")
    print("="*70)
    print(f"\n📍 Login at: http://{config.host}:{config.port}/login")
    print(f"📊 Health check: http://{config.host}:{config.port}/health")
    print("="*70 + "\n")
    
    if not config.debug:
        print("⚠️  For production, use: gunicorn -w 2 --threads 4 -b 0.0.0.0:8080 flask_app:app\n")
    
    app.run(
        host=config.host,
        port=config.port,
        debug=config.debug,
        use_reloader=False,
        threaded=True
    )