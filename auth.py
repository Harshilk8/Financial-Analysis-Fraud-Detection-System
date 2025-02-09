import streamlit as st
import hashlib
from sqlalchemy.orm import Session
from models import User, get_db
from sqlalchemy.exc import IntegrityError

def get_current_db():
    """Get database session"""
    for db in get_db():
        return db

def initialize_auth():
    """Initialize authentication - no longer needed with database"""
    pass

def hash_password(password):
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

def create_user(username, password):
    """Create a new user in the database"""
    db = get_current_db()
    hashed_password = hash_password(password)

    user = User(
        username=username,
        password_hash=hashed_password
    )

    try:
        db.add(user)
        db.commit()
        return True
    except IntegrityError:
        db.rollback()
        return False

def check_password(username, password):
    """Verify user credentials against database"""
    db = get_current_db()
    user = db.query(User).filter(User.username == username).first()

    if not user:
        return False

    return user.password_hash == hash_password(password)

def get_user_id(username):
    """Get user ID from username"""
    db = get_current_db()
    user = db.query(User).filter(User.username == username).first()
    return user.id if user else None