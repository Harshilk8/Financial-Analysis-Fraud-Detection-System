import streamlit as st
import hashlib
import json
import os

def initialize_auth():
    """Initialize authentication storage"""
    if 'users' not in st.session_state:
        if os.path.exists('users.json'):
            with open('users.json', 'r') as f:
                st.session_state.users = json.load(f)
        else:
            st.session_state.users = {}

def save_users():
    """Save users to file"""
    with open('users.json', 'w') as f:
        json.dump(st.session_state.users, f)

def hash_password(password):
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

def create_user(username, password):
    """Create a new user"""
    if username in st.session_state.users:
        return False
    
    st.session_state.users[username] = hash_password(password)
    save_users()
    return True

def check_password(username, password):
    """Verify user credentials"""
    if username not in st.session_state.users:
        return False
    
    return st.session_state.users[username] == hash_password(password)
