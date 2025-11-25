#!/usr/bin/env python3
"""
streamlit_health_assistant.py
AI-Powered Connected Health Ecosystem for Pakistan
Multi-Agent System with Voice Support, Medical Diagnosis, and Health Services
"""

import os
import sys
import time
import streamlit as st
import requests
from collections import Counter
from typing import Dict, Optional
from openai import OpenAI
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict
from dotenv import load_dotenv
import base64
from audio_recorder_streamlit import audio_recorder
from PIL import Image
import io
import json

# Load .env file
load_dotenv()

# ===========================
# Page Config
# ===========================
st.set_page_config(
    page_title="🏥 Pak Health AI Assistant",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===========================
# Custom CSS
# ===========================
st.markdown("""
<style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    .fancy-card {
        background: white;
        padding: 20px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        border: 1px solid #e8e8e8;
        margin-bottom: 20px;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #f8f9fa;
        padding: 8px;
        border-radius: 12px;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 8px;
        padding: 8px 16px;
        font-weight: 500;
        color: #666;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #00b4d8 0%, #0077b6 100%);
        color: white !important;
    }
    
    .stButton > button {
        border-radius: 8px;
        font-weight: 500;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    .stChatMessage {
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    
    .info-box {
        background: #e0f2fe;
        padding: 12px;
        border-radius: 8px;
        border-left: 4px solid #0077b6;
        margin: 10px 0;
    }
    
    .success-box {
        background: #f0fdf4;
        padding: 12px;
        border-radius: 8px;
        border-left: 4px solid #22c55e;
        margin: 10px 0;
    }
    
    .warning-box {
        background: #fef3c7;
        padding: 12px;
        border-radius: 8px;
        border-left: 4px solid #f59e0b;
        margin: 10px 0;
    }
    
    .icon-badge {
        background: linear-gradient(135deg, #00b4d8 0%, #0077b6 100%);
        width: 40px;
        height: 40px;
        border-radius: 10px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-right: 12px;
        font-size: 20px;
    }
    
    .placeholder-box {
        padding: 60px 20px;
        background: #f8f9fa;
        border-radius: 10px;
        text-align: center;
        border: 2px dashed #ddd;
    }
</style>
""", unsafe_allow_html=True)

# ===========================
# Configuration
# ===========================
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error("❌ OPENAI_API_KEY not set. Please configure it in your .env file.")
    st.stop()

try:
    client = OpenAI(api_key=OPENAI_API_KEY)
except TypeError as e:
    st.error(f"❌ OpenAI library version error. Please run: pip install --upgrade openai")
    st.error(f"Error details: {str(e)}")
    st.stop()

# Pakistan Health Data
EMERGENCY_CONTACTS = {
    "Ambulance": "1122",
    "Rescue": "1122",
    "Edhi Ambulance": "115",
    "Chippa Ambulance": "1020",
    "Health Helpline": "1166",
    "Poison Control": "+92-21-99201534"
}

MAJOR_HOSPITALS = {
    "Lahore": [
        {"name": "Shaukat Khanum Memorial Cancer Hospital", "phone": "042-111-155-555", "type": "Cancer"},
        {"name": "Services Hospital", "phone": "042-99210326", "type": "General"},
        {"name": "Jinnah Hospital", "phone": "042-99231441", "type": "General"},
        {"name": "Punjab Institute of Cardiology", "phone": "042-99203801", "type": "Cardiology/Heart"},
        {"name": "Children Hospital Lahore", "phone": "042-99204401", "type": "Pediatric"},
        {"name": "Fatima Memorial Hospital", "phone": "042-111-343-000", "type": "General"},
        {"name": "Shaikh Zayed Hospital", "phone": "042-99230671", "type": "General"},
        {"name": "Mayo Hospital", "phone": "042-99231031", "type": "General"},
        {"name": "Sir Ganga Ram Hospital", "phone": "042-99211351", "type": "General"}
    ],
    "Karachi": [
        {"name": "Aga Khan University Hospital", "phone": "021-111-911-911", "type": "General"},
        {"name": "Liaquat National Hospital", "phone": "021-111-456-456", "type": "General"},
        {"name": "Indus Hospital", "phone": "021-111-111-347", "type": "General/Free"},
        {"name": "National Institute of Cardiovascular Diseases", "phone": "021-99201201", "type": "Cardiology/Heart"},
        {"name": "Ziauddin Hospital", "phone": "021-111-942-942", "type": "General"},
        {"name": "South City Hospital", "phone": "021-111-772-772", "type": "General"},
        {"name": "Jinnah Postgraduate Medical Centre", "phone": "021-99215740", "type": "General"},
        {"name": "Civil Hospital Karachi", "phone": "021-99215740", "type": "General/Emergency"}
    ],
    "Islamabad": [
        {"name": "PIMS Hospital", "phone": "051-9261170", "type": "General"},
        {"name": "Shifa International", "phone": "051-111-202-333", "type": "General"},
        {"name": "Polyclinic Hospital", "phone": "051-9214971", "type": "General"},
        {"name": "Armed Forces Institute of Cardiology", "phone": "051-9271101", "type": "Cardiology/Heart"},
        {"name": "Children Hospital PIMS", "phone": "051-9260500", "type": "Pediatric"},
        {"name": "Islamabad Diagnostic Centre", "phone": "051-111-043-043", "type": "General"},
        {"name": "Maroof International Hospital", "phone": "051-111-222-357", "type": "General"},
        {"name": "Quaid-e-Azam International Hospital", "phone": "051-5491016", "type": "General"}
    ],
    "Rawalpindi": [
        {"name": "Holy Family Hospital", "phone": "051-9290241", "type": "General"},
        {"name": "Benazir Bhutto Hospital", "phone": "051-9290271", "type": "General"},
        {"name": "Fauji Foundation Hospital", "phone": "051-5489547", "type": "General"},
        {"name": "Combined Military Hospital (CMH)", "phone": "051-9271011", "type": "General"},
        {"name": "District Headquarters Hospital", "phone": "051-9290404", "type": "General/Emergency"}
    ],
    "Peshawar": [
        {"name": "Hayatabad Medical Complex", "phone": "091-9217140", "type": "General"},
        {"name": "Lady Reading Hospital", "phone": "091-9211430", "type": "General"},
        {"name": "Khyber Teaching Hospital", "phone": "091-9216340", "type": "General"},
        {"name": "Northwest General Hospital", "phone": "091-5844001", "type": "General"},
        {"name": "Rehman Medical Institute", "phone": "091-5838888", "type": "General"}
    ],
    "Faisalabad": [
        {"name": "Allied Hospital", "phone": "041-9220081", "type": "General"},
        {"name": "DHQ Hospital Faisalabad", "phone": "041-9220036", "type": "General/Emergency"},
        {"name": "Faisalabad Institute of Cardiology", "phone": "041-9220017", "type": "Cardiology/Heart"},
        {"name": "Children Hospital Faisalabad", "phone": "041-9220036", "type": "Pediatric"},
        {"name": "General Hospital Ghulam Muhammad Abad", "phone": "041-9220404", "type": "General"}
    ],
    "Multan": [
        {"name": "Nishtar Hospital", "phone": "061-9200215", "type": "General"},
        {"name": "Nishtar Medical University Hospital", "phone": "061-9200206", "type": "General"},
        {"name": "Bakhtawar Amin Hospital", "phone": "061-6510652", "type": "General"},
        {"name": "Multan Institute of Cardiology", "phone": "061-9200811", "type": "Cardiology/Heart"},
        {"name": "Children Hospital Multan", "phone": "061-4588491", "type": "Pediatric"}
    ],
    "Quetta": [
        {"name": "Bolan Medical Complex Hospital", "phone": "081-9202405", "type": "General"},
        {"name": "Sandeman Provincial Hospital", "phone": "081-9202671", "type": "General"},
        {"name": "Combined Military Hospital Quetta", "phone": "081-9201382", "type": "General"}
    ],
    "Sialkot": [
        {"name": "Allama Iqbal Memorial Hospital", "phone": "052-9250374", "type": "General"},
        {"name": "Civil Hospital Sialkot", "phone": "052-9250204", "type": "General/Emergency"},
        {"name": "Islam International Hospital", "phone": "052-4265301", "type": "General"}
    ]
}

# Add this after MAJOR_HOSPITALS definition

DOCTORS_DATABASE = {
    "Lahore": [
        {
            "name": "Dr. Ahmed Hassan",
            "specialty": "General Physician",
            "qualification": "MBBS, FCPS",
            "hospital": "Shaikh Zayed Hospital",
            "experience": "15 years",
            "fee": 1500,
            "phone": "042-99230671",
            "timings": "Mon-Sat: 9 AM - 1 PM, 5 PM - 8 PM",
            "languages": "Urdu, English, Punjabi"
        },
        {
            "name": "Dr. Fatima Noor",
            "specialty": "Dermatologist",
            "qualification": "MBBS, FCPS (Dermatology)",
            "hospital": "Services Hospital",
            "experience": "12 years",
            "fee": 2000,
            "phone": "042-99210326",
            "timings": "Mon-Fri: 2 PM - 6 PM",
            "languages": "Urdu, English"
        },
        {
            "name": "Dr. Imran Malik",
            "specialty": "Cardiologist",
            "qualification": "MBBS, FCPS (Cardiology)",
            "hospital": "Punjab Institute of Cardiology",
            "experience": "18 years",
            "fee": 2500,
            "phone": "042-99203801",
            "timings": "Mon-Sat: 10 AM - 2 PM",
            "languages": "Urdu, English"
        },
        {
            "name": "Dr. Sarah Khan",
            "specialty": "Gynecologist",
            "qualification": "MBBS, FCPS (Gynecology)",
            "hospital": "Jinnah Hospital",
            "experience": "10 years",
            "fee": 1800,
            "phone": "042-99231441",
            "timings": "Mon-Sat: 4 PM - 8 PM",
            "languages": "Urdu, English, Punjabi"
        },
        {
            "name": "Dr. Ali Raza",
            "specialty": "Pediatrician",
            "qualification": "MBBS, FCPS (Pediatrics)",
            "hospital": "Children Hospital Lahore",
            "experience": "14 years",
            "fee": 1500,
            "phone": "042-99204401",
            "timings": "Daily: 9 AM - 12 PM, 6 PM - 9 PM",
            "languages": "Urdu, English, Punjabi"
        },
        {
            "name": "Dr. Hassan Mahmood",
            "specialty": "Orthopedic Surgeon",
            "qualification": "MBBS, FCPS (Orthopedics)",
            "hospital": "Fatima Memorial Hospital",
            "experience": "16 years",
            "fee": 2200,
            "phone": "042-111-343-000",
            "timings": "Mon-Fri: 3 PM - 7 PM",
            "languages": "Urdu, English"
        }
    ],
    "Karachi": [
        {
            "name": "Dr. Ayesha Siddiqui",
            "specialty": "General Physician",
            "qualification": "MBBS, FCPS",
            "hospital": "Aga Khan University Hospital",
            "experience": "12 years",
            "fee": 2500,
            "phone": "021-111-911-911",
            "timings": "Mon-Sat: 9 AM - 1 PM",
            "languages": "Urdu, English"
        },
        {
            "name": "Dr. Kamran Ahmed",
            "specialty": "Cardiologist",
            "qualification": "MBBS, FCPS (Cardiology)",
            "hospital": "National Institute of Cardiovascular Diseases",
            "experience": "20 years",
            "fee": 3000,
            "phone": "021-99201201",
            "timings": "Mon-Fri: 10 AM - 2 PM",
            "languages": "Urdu, English, Sindhi"
        },
        {
            "name": "Dr. Nadia Jamil",
            "specialty": "Dermatologist",
            "qualification": "MBBS, FCPS (Dermatology)",
            "hospital": "Liaquat National Hospital",
            "experience": "11 years",
            "fee": 2200,
            "phone": "021-111-456-456",
            "timings": "Tue-Sat: 3 PM - 7 PM",
            "languages": "Urdu, English"
        },
        {
            "name": "Dr. Faraz Ali",
            "specialty": "ENT Specialist",
            "qualification": "MBBS, FCPS (ENT)",
            "hospital": "Ziauddin Hospital",
            "experience": "13 years",
            "fee": 1800,
            "phone": "021-111-942-942",
            "timings": "Mon-Sat: 4 PM - 8 PM",
            "languages": "Urdu, English, Sindhi"
        },
        {
            "name": "Dr. Mehreen Abbas",
            "specialty": "Gynecologist",
            "qualification": "MBBS, FCPS (Gynecology)",
            "hospital": "South City Hospital",
            "experience": "9 years",
            "fee": 2000,
            "phone": "021-111-772-772",
            "timings": "Mon-Fri: 2 PM - 6 PM",
            "languages": "Urdu, English"
        }
    ],
    "Islamabad": [
        {
            "name": "Dr. Usman Tariq",
            "specialty": "General Physician",
            "qualification": "MBBS, FCPS",
            "hospital": "Pakistan Institute of Medical Sciences (PIMS)",
            "experience": "14 years",
            "fee": 1800,
            "phone": "051-9261170",
            "timings": "Mon-Sat: 9 AM - 1 PM, 5 PM - 8 PM",
            "languages": "Urdu, English"
        },
        {
            "name": "Dr. Maria Iqbal",
            "specialty": "Gynecologist",
            "qualification": "MBBS, FCPS (Gynecology)",
            "hospital": "Shifa International Hospital",
            "experience": "10 years",
            "fee": 2500,
            "phone": "051-111-202-333",
            "timings": "Mon-Sat: 3 PM - 7 PM",
            "languages": "Urdu, English"
        },
        {
            "name": "Dr. Bilal Khan",
            "specialty": "Cardiologist",
            "qualification": "MBBS, MD (Cardiology)",
            "hospital": "Armed Forces Institute of Cardiology",
            "experience": "17 years",
            "fee": 2800,
            "phone": "051-9271101",
            "timings": "Mon-Fri: 10 AM - 2 PM",
            "languages": "Urdu, English"
        },
        {
            "name": "Dr. Saba Rashid",
            "specialty": "Dermatologist",
            "qualification": "MBBS, FCPS (Dermatology)",
            "hospital": "Islamabad Diagnostic Centre",
            "experience": "8 years",
            "fee": 2000,
            "phone": "051-111-043-043",
            "timings": "Tue-Sat: 4 PM - 8 PM",
            "languages": "Urdu, English"
        },
        {
            "name": "Dr. Waqar Ahmed",
            "specialty": "Pediatrician",
            "qualification": "MBBS, FCPS (Pediatrics)",
            "hospital": "Children Hospital PIMS",
            "experience": "12 years",
            "fee": 1600,
            "phone": "051-9260500",
            "timings": "Daily: 8 AM - 12 PM, 6 PM - 9 PM",
            "languages": "Urdu, English"
        }
    ],
    "Rawalpindi": [
        {
            "name": "Dr. Asim Javed",
            "specialty": "General Physician",
            "qualification": "MBBS, FCPS",
            "hospital": "Holy Family Hospital",
            "experience": "11 years",
            "fee": 1200,
            "phone": "051-9290241",
            "timings": "Mon-Sat: 8 AM - 2 PM",
            "languages": "Urdu, English, Punjabi"
        },
        {
            "name": "Dr. Hina Aslam",
            "specialty": "Gynecologist",
            "qualification": "MBBS, FCPS (Gynecology)",
            "hospital": "Benazir Bhutto Hospital",
            "experience": "13 years",
            "fee": 1500,
            "phone": "051-9290271",
            "timings": "Mon-Fri: 2 PM - 6 PM",
            "languages": "Urdu, English"
        },
        {
            "name": "Dr. Shahid Mahmood",
            "specialty": "Orthopedic Surgeon",
            "qualification": "MBBS, FCPS (Orthopedics)",
            "hospital": "Fauji Foundation Hospital",
            "experience": "15 years",
            "fee": 2000,
            "phone": "051-5489547",
            "timings": "Mon-Fri: 3 PM - 7 PM",
            "languages": "Urdu, English, Punjabi"
        }
    ],
    "Faisalabad": [
        {
            "name": "Dr. Amjad Ali",
            "specialty": "General Physician",
            "qualification": "MBBS, FCPS",
            "hospital": "Allied Hospital",
            "experience": "16 years",
            "fee": 1000,
            "phone": "041-9220081",
            "timings": "Mon-Sat: 9 AM - 1 PM, 5 PM - 8 PM",
            "languages": "Urdu, English, Punjabi"
        },
        {
            "name": "Dr. Rabia Nasir",
            "specialty": "Pediatrician",
            "qualification": "MBBS, FCPS (Pediatrics)",
            "hospital": "Children Hospital Faisalabad",
            "experience": "9 years",
            "fee": 1200,
            "phone": "041-9220036",
            "timings": "Daily: 9 AM - 12 PM, 6 PM - 9 PM",
            "languages": "Urdu, English, Punjabi"
        },
        {
            "name": "Dr. Tariq Saeed",
            "specialty": "Cardiologist",
            "qualification": "MBBS, FCPS (Cardiology)",
            "hospital": "Faisalabad Institute of Cardiology",
            "experience": "14 years",
            "fee": 2000,
            "phone": "041-9220017",
            "timings": "Mon-Fri: 10 AM - 2 PM",
            "languages": "Urdu, English, Punjabi"
        }
    ],
    "Multan": [
        {
            "name": "Dr. Zahid Hussain",
            "specialty": "General Physician",
            "qualification": "MBBS, FCPS",
            "hospital": "Nishtar Hospital",
            "experience": "13 years",
            "fee": 1000,
            "phone": "061-9200215",
            "timings": "Mon-Sat: 8 AM - 2 PM",
            "languages": "Urdu, English, Saraiki"
        },
        {
            "name": "Dr. Samina Malik",
            "specialty": "Gynecologist",
            "qualification": "MBBS, FCPS (Gynecology)",
            "hospital": "Bakhtawar Amin Hospital",
            "experience": "10 years",
            "fee": 1500,
            "phone": "061-6510652",
            "timings": "Mon-Fri: 3 PM - 7 PM",
            "languages": "Urdu, English, Saraiki"
        }
    ],
    "Peshawar": [
        {
            "name": "Dr. Nasir Khan",
            "specialty": "General Physician",
            "qualification": "MBBS, FCPS",
            "hospital": "Hayatabad Medical Complex",
            "experience": "12 years",
            "fee": 1200,
            "phone": "091-9217140",
            "timings": "Mon-Sat: 9 AM - 1 PM, 5 PM - 8 PM",
            "languages": "Urdu, English, Pashto"
        },
        {
            "name": "Dr. Ayesha Bibi",
            "specialty": "Pediatrician",
            "qualification": "MBBS, DCH",
            "hospital": "Lady Reading Hospital",
            "experience": "11 years",
            "fee": 1000,
            "phone": "091-9211430",
            "timings": "Daily: 8 AM - 12 PM, 6 PM - 9 PM",
            "languages": "Urdu, English, Pashto"
        }
    ]
}

SPECIALTIES_LIST = [
    "General Physician",
    "Cardiologist",
    "Dermatologist",
    "Pediatrician",
    "Gynecologist",
    "Orthopedic Surgeon",
    "ENT Specialist",
    "Psychiatrist",
    "Dentist",
    "Ophthalmologist"
]

MEDICINE_PRICES = {
    "paracetamol": {"brand": "Panadol", "price": 3, "generic": 1},
    "ibuprofen": {"brand": "Brufen", "price": 8, "generic": 3},
    "amoxicillin": {"brand": "Augmentin", "price": 250, "generic": 80},
    "omeprazole": {"brand": "Losec", "price": 180, "generic": 50},
    "metformin": {"brand": "Glucophage", "price": 120, "generic": 40}
}

# ===========================
# State Definition
# ===========================
class AgentState(TypedDict):
    """Shared state for all agents"""
    user_input: str
    agent_type: str
    query: str
    medical_analysis: Optional[Dict]
    hospital_data: Optional[Dict]
    medicine_data: Optional[Dict]
    voice_transcript: Optional[str]
    gpt_response: str
    spoken_response: bool
    history: list
    patient_context: Dict
    agent_used: str
    image_data: Optional[str]
    symptom_analysis: Optional[Dict]
    language: str
    original_language: str
    emergency_status: bool


# ===========================
# LANGUAGE DETECTION & TRANSLATION
# ===========================
def detect_language(text: str) -> str:
    """Detect if text is in Urdu or English"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a language detector. Respond with only 'urdu' or 'english' based on the input text."
                },
                {
                    "role": "user",
                    "content": f"What language is this text in? Text: {text}"
                }
            ],
            temperature=0.3,
            max_tokens=10
        )
        
        detected = response.choices[0].message.content.lower().strip()
        return "urdu" if "urdu" in detected else "english"
    except:
        urdu_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
        return "urdu" if urdu_chars > len(text) * 0.3 else "english"


def translate_to_english(urdu_text: str) -> str:
    """Translate Urdu text to English"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a professional Urdu to English translator specializing in medical terminology. Translate accurately, preserving medical terms. Respond with only the English translation."
                },
                {
                    "role": "user",
                    "content": urdu_text
                }
            ],
            temperature=0.3
        )
        
        return response.choices[0].message.content.strip()
    except Exception as e:
        return urdu_text


def translate_to_urdu(english_text: str) -> str:
    """Translate English text to Urdu"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": """You are a professional English to Urdu translator specializing in medical terminology.

IMPORTANT INSTRUCTIONS:
1. Translate to Urdu accurately with proper medical terms
2. Use proper Urdu script (right-to-left)
3. Keep medical terms Pakistani patients understand
4. Preserve markdown formatting (**, *, bullets, numbers)
5. Keep numbers in Western format (e.g., 500, not ۵۰۰)
6. Keep phone numbers, prices unchanged
7. Keep emojis in original position
8. Maintain structure: headings, bullet points, lists

Respond with only Urdu translation maintaining exact formatting."""
                },
                {
                    "role": "user",
                    "content": english_text
                }
            ],
            temperature=0.3
        )
        
        translated = response.choices[0].message.content.strip()
        translated = translated.replace('** ', '**').replace(' **', '**')
        
        return translated
    except Exception as e:
        return english_text


def language_agent(state: AgentState) -> AgentState:
    """Language Agent - Handles translation"""
    user_input = state["user_input"]
    
    detected_lang = detect_language(user_input)
    state["original_language"] = detected_lang
    
    if detected_lang == "urdu":
        english_query = translate_to_english(user_input)
        state["query"] = english_query
        if state.get("language") == "english":
            state["language"] = "urdu"
    else:
        state["query"] = user_input
    
    return state


def translate_response(state: AgentState) -> AgentState:
    """Translate response back to user's language if needed"""
    should_translate_to_urdu = (
        state.get("language") == "urdu" or 
        state.get("original_language") == "urdu"
    )
    
    if should_translate_to_urdu:
        urdu_response = translate_to_urdu(state["gpt_response"])
        state["gpt_response"] = urdu_response
    
    return state


# ===========================
# 1. SYMPTOM CHECKER AGENT
# ===========================
def symptom_checker_agent(state: AgentState) -> AgentState:
    """AI-powered symptom analysis and preliminary diagnosis"""
    query = state["query"].lower()
    state["agent_used"] = "🩺 Symptom Checker"
    
    # Check for emergency symptoms
    emergency_keywords = ["chest pain", "difficulty breathing", "severe bleeding", "unconscious", 
                          "stroke", "heart attack", "severe injury", "poisoning", "suicide"]
    
    is_emergency = any(keyword in query for keyword in emergency_keywords)
    state["emergency_status"] = is_emergency
    
    if is_emergency:
        state["gpt_response"] = f"""⚠️ EMERGENCY ALERT ⚠️

This appears to be a medical emergency!

IMMEDIATE ACTION REQUIRED:
📞 Call Ambulance: 1122 (Pakistan Emergency)
📞 Alternative: Edhi 115, Chippa 1020

Get to nearest hospital immediately or call emergency services.

This system provides information only. For emergencies, seek immediate medical attention!"""
        return state
    
    # Perform symptom analysis
    prompt = f"""You are an AI medical assistant for Pakistan's healthcare system.

Patient Query: {query}

Provide a comprehensive symptom analysis:

1. POSSIBLE CONDITIONS (list 2-3 most likely conditions)
2. SEVERITY ASSESSMENT (Low/Medium/High)
3. RECOMMENDED ACTIONS
4. WHEN TO SEE A DOCTOR
5. HOME CARE TIPS (if applicable)
6. RED FLAGS (warning signs to watch for)

IMPORTANT:
- Use simple language for Pakistani patients
- Consider common diseases in Pakistan
- Be cautious and recommend doctor visits when uncertain
- Include disclaimer about seeking professional medical advice
- No bullet points, write in paragraphs

Keep response under 300 words."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a medical AI assistant specializing in primary healthcare for Pakistan."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.6
    )
    
    analysis = response.choices[0].message.content
    
    state["gpt_response"] = f"""Symptom Analysis

{analysis}

⚕️ Disclaimer: This is AI-generated information for educational purposes only. Please consult a qualified doctor for accurate diagnosis and treatment."""
    
    state["symptom_analysis"] = {"query": query, "analysis": analysis, "emergency": is_emergency}
    
    return state


# ===========================
# 2. HOSPITAL FINDER AGENT
# ===========================
def hospital_finder_agent(state: AgentState) -> AgentState:
    """Find nearby hospitals and healthcare facilities"""
    query = state["query"].lower()
    state["agent_used"] = "🏥 Hospital Finder"
    
    # Extract city from query or patient context
    city = None
    
    # First, try to find city in the query itself
    for c in MAJOR_HOSPITALS.keys():
        if c.lower() in query:
            city = c
            break
    
    # If not found in query, use patient context
    if not city:
        patient_city = state["patient_context"].get("city")
        if patient_city and patient_city in MAJOR_HOSPITALS and patient_city != "Select City":
            city = patient_city
    
    # If still no city found, ask user to specify
    if not city:
        available_cities = ", ".join(MAJOR_HOSPITALS.keys())
        state["gpt_response"] = f"""Please specify a city to find hospitals.

Available cities: {available_cities}

Example: "Find hospital in Karachi" or "Show hospitals in Islamabad"

You can also ask for specific types like:
- Cancer hospitals
- Heart hospitals
- Emergency centers
- General hospitals"""
        return state
    
    # Extract specialty if mentioned
    specialty = None
    specialties = ["cancer", "heart", "cardiology", "general", "emergency", "pediatric", "maternity"]
    for s in specialties:
        if s in query:
            specialty = s
            break
    
    hospitals = MAJOR_HOSPITALS.get(city, [])
    
    # If no hospitals in that city
    if not hospitals:
        available_cities = ", ".join(MAJOR_HOSPITALS.keys())
        state["gpt_response"] = f"""Sorry, we don't have hospital data for {city} yet.

Available cities: {available_cities}

Please choose from one of these cities."""
        return state
    
    response = f"""🏥 Hospital Information for {city}\n\n"""
    
    if specialty:
        filtered = [h for h in hospitals if specialty.lower() in h["type"].lower()]
        if filtered:
            hospitals = filtered
            response += f"Showing {specialty.title()} hospitals:\n\n"
        else:
            response += f"No specific {specialty} hospitals found. Showing all hospitals:\n\n"
    
    for i, hospital in enumerate(hospitals, 1):
        response += f"""**{i}. {hospital['name']}**
   📋 Type: {hospital['type']}
   📞 Phone: {hospital['phone']}

"""
    
    response += f"""**Emergency Numbers:**
📞 Ambulance: 1122
📞 Edhi: 115
📞 Chippa: 1020

💡 Tip: Call ahead to confirm availability and services."""
    
    state["gpt_response"] = response
    state["hospital_data"] = {"city": city, "hospitals": hospitals}
    
    return state


# ===========================
# 3. MEDICINE INFORMATION AGENT
# ===========================
def medicine_info_agent(state: AgentState) -> AgentState:
    """Provide medicine information, prices, and alternatives"""
    query = state["query"].lower()
    state["agent_used"] = "💊 Medicine Information"
    
    # Search for medicine in query
    found_medicine = None
    for med in MEDICINE_PRICES.keys():
        if med in query:
            found_medicine = med
            break
    
    if found_medicine:
        med_info = MEDICINE_PRICES[found_medicine]
        
        # Get detailed info from GPT
        prompt = f"""Provide detailed information about {found_medicine}:

1. What it treats
2. Common dosage
3. Side effects
4. Precautions
5. When to avoid

Keep it simple for Pakistani patients. Write in paragraphs, no bullet points. Under 200 words."""

        gpt_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6
        )
        
        info = gpt_response.choices[0].message.content
        
        response = f"""Medicine Information: {found_medicine.title()}

Price Comparison:
Brand ({med_info['brand']}): Rs. {med_info['price']} per unit
Generic: Rs. {med_info['generic']} per unit
💰 Savings: Rs. {med_info['price'] - med_info['generic']} with generic

{info}

⚠️ Important: Take medicines only as prescribed by your doctor. This information is for educational purposes only."""
        
        state["medicine_data"] = med_info
    else:
        # General query about medicines
        prompt = f"""Answer this medicine-related question for Pakistani patients: {query}

Provide practical, safe advice. Be conservative and recommend consulting pharmacist/doctor when needed.
Write in simple paragraphs, no bullet points. Under 200 words."""

        gpt_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.6
        )
        
        response = gpt_response.choices[0].message.content + "\n\n⚠️ Always consult a healthcare professional before taking any medication."
    
    state["gpt_response"] = response
    return state


# ===========================
# 4. MEDICAL IMAGE ANALYSIS AGENT
# ===========================
def analyze_medical_image(image_base64: str, media_type: str) -> Dict:
    """Analyze medical images (skin conditions, wounds, etc.)"""
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{media_type};base64,{image_base64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": """You are a medical AI analyzing this image. Provide:

1. What you see (describe the condition)
2. Possible medical conditions (2-3 possibilities)
3. Severity level (1-5, where 5 is most severe)
4. Recommended actions
5. When to see a doctor immediately
6. Home care tips (if applicable)

Respond in valid JSON:
{
  "observation": "string",
  "possibleConditions": ["string"],
  "severityLevel": number,
  "recommendations": ["string"],
  "seekMedicalAttention": "string",
  "homeCare": ["string"],
  "confidence": "High/Medium/Low"
}

CRITICAL: Add disclaimer that this is not a replacement for professional medical diagnosis."""
                        }
                    ]
                }
            ],
            max_tokens=1000
        )
        
        text_content = response.choices[0].message.content
        text_content = text_content.replace('```json', '').replace('```', '').strip()
        
        return json.loads(text_content)
    except Exception as e:
        return {"error": str(e)}


def medical_image_agent(state: AgentState) -> AgentState:
    """Medical Image Analysis Agent"""
    state["agent_used"] = "🔬 Medical Image Analysis"
    
    if not state.get("image_data"):
        state["gpt_response"] = "Please upload a medical image (skin condition, wound, rash, etc.) for analysis."
        return state
    
    analysis = analyze_medical_image(state["image_data"], "image/jpeg")
    
    if "error" in analysis:
        state["gpt_response"] = f"Error analyzing image: {analysis['error']}"
        return state
    
    state["medical_analysis"] = analysis
    
    response = f"""Medical Image Analysis Results

Observation: {analysis.get('observation', 'N/A')}

Possible Conditions:
"""
    
    for condition in analysis.get('possibleConditions', []):
        response += f"- {condition}\n"
    
    response += f"""
Severity Level: {analysis.get('severityLevel', 0)} out of 5
Confidence: {analysis.get('confidence', 'Unknown')}

Recommendations:
"""
    
    for rec in analysis.get('recommendations', []):
        response += f"- {rec}\n"
    
    response += f"""
When to See Doctor:
{analysis.get('seekMedicalAttention', 'Consult a doctor for proper diagnosis')}

Home Care (if applicable):
"""
    
    for care in analysis.get('homeCare', []):
        response += f"- {care}\n"
    
    response += """
⚠️ IMPORTANT DISCLAIMER:
This is an AI analysis for informational purposes only. It is NOT a substitute for professional medical diagnosis. Please consult a qualified healthcare provider for accurate diagnosis and treatment."""
    
    state["gpt_response"] = response
    return state


# ===========================
# 5. HEALTH ADVISOR AGENT
# ===========================
def health_advisor_agent(state: AgentState) -> AgentState:
    """General health advice, wellness tips, disease prevention"""
    query = state["query"]
    state["agent_used"] = "🌟 Health Advisor"
    
    # Check if health-related
    health_keywords = ["health", "wellness", "diet", "nutrition", "exercise", "prevention",
                      "vaccine", "immunity", "sleep", "stress", "mental health", "fitness",
                      "weight", "diabetes", "blood pressure", "cholesterol", "vitamin"]
    
    if not any(keyword in query.lower() for keyword in health_keywords):
        state["gpt_response"] = "❌ I can only help with health-related questions. Please ask about symptoms, medicines, hospitals, or health advice."
        return state
    
    prompt = f"""You are a health advisor for Pakistani patients.

Question: {query}

Provide practical health advice considering:
- Pakistani dietary habits
- Local resources and facilities
- Cultural context
- Affordable solutions
- Preventive measures

Write in simple, clear paragraphs (no bullet points).
Be specific and actionable.
Keep under 250 words."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a health and wellness advisor for Pakistan."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.6
    )
    
    advice = response.choices[0].message.content
    
    state["gpt_response"] = f"""{advice}

💡 Remember: For personalized medical advice, always consult with a qualified healthcare professional."""
    
    return state


# ===========================
# 2. DOCTOR FINDER & APPOINTMENT AGENT
# ===========================
def doctor_finder_agent(state: AgentState) -> AgentState:
    """Find doctors by specialty and location for appointment booking"""
    query = state["query"].lower()
    state["agent_used"] = "👨‍⚕ Doctor Finder"
    
    # Extract city from query or patient context
    city = None
    
    # First, try to find city in the query itself
    for c in DOCTORS_DATABASE.keys():
        if c.lower() in query:
            city = c
            break
    
    # If not found in query, use patient context
    if not city:
        patient_city = state["patient_context"].get("city")
        if patient_city and patient_city in DOCTORS_DATABASE:
            city = patient_city
    
    # Default to Lahore if still not found
    if not city:
        city = "Lahore"
    
    # Extract specialty
    specialty = None
    for spec in SPECIALTIES_LIST:
        if spec.lower() in query:
            specialty = spec
            break
    
    # Get doctors from database
    doctors = DOCTORS_DATABASE.get(city, [])
    
    # Filter by specialty if specified
    if specialty:
        doctors = [d for d in doctors if d["specialty"].lower() == specialty.lower()]
    
    if not doctors:
        state["gpt_response"] = f"""No doctors found matching your criteria in {city}.

Available specialties in {city}:
{chr(10).join(['- ' + d['specialty'] for d in DOCTORS_DATABASE.get(city, [])])}

Try searching for a different specialty or city."""
        return state
    
    # Format response with PROPER MARKDOWN (no == separators)
    response = f"""🏥 Doctor Directory - {city}\n\n"""
    
    if specialty:
        response += f"**Specialty:** {specialty}\n\n"
    
    for i, doctor in enumerate(doctors, 1):
        response += f"""**{i}. {doctor['name']}**

🩺 Specialty: {doctor['specialty']}
🎓 Qualification: {doctor['qualification']}
🏥 Hospital: {doctor['hospital']}
💼 Experience: {doctor['experience']}
💰 Consultation Fee: Rs. {doctor['fee']}
📞 Phone: {doctor['phone']}
⏰ Timings: {doctor['timings']}
🗣 Languages: {doctor['languages']}

---

"""
    
    response += f"""
**📞 To Book Appointment:**
- Call the doctor's number directly
- Visit hospital reception
- Use online platforms: Marham, Oladoc

**💡 Tips:**
- Call ahead to confirm timings
- Bring previous medical reports
- Arrive 15 minutes early
- Carry ID and insurance card if applicable

**Emergency: Call 1122**"""
    
    state["gpt_response"] = response
    state["hospital_data"] = {"city": city, "doctors": doctors, "specialty": specialty}
    
    return state
# ===========================
# 7. EMERGENCY RESPONSE AGENT
# ===========================
def emergency_agent(state: AgentState) -> AgentState:
    """Handle medical emergencies and provide critical information"""
    state["agent_used"] = "🚨 Emergency Response"
    
    response = """🚨 MEDICAL EMERGENCY RESPONSE 🚨

IMMEDIATE ACTIONS:
1. Stay Calm
2. Call Emergency Services NOW

📞 EMERGENCY NUMBERS:
━━━━━━━━━━━━━━━━━━━━━
🚑 Ambulance: 1122
🚑 Rescue 1122: Province-wide
🚑 Edhi: 115
🚑 Chippa: 1020
☎️  Health Helpline: 1166
🏥 Poison Control: +92-21-99201534

WHAT TO DO WHILE WAITING:
"""
    
    query_lower = state["query"].lower()
    
    if "bleeding" in query_lower:
        response += """
For Severe Bleeding:
- Apply direct pressure with clean cloth
- Elevate the injured area
- Don't remove embedded objects
- Keep patient warm"""
    
    elif "breathing" in query_lower or "choking" in query_lower:
        response += """
For Breathing Problems:
- Sit patient upright
- Loosen tight clothing
- Check for obstructions
- Monitor consciousness"""
    
    elif "chest pain" in query_lower or "heart" in query_lower:
        response += """
For Chest Pain:
- Have patient sit/rest
- Loosen tight clothing
- Give aspirin if available
- Monitor vital signs"""
    
    elif "burn" in query_lower:
        response += """
For Burns:
- Cool with running water (10-20 min)
- Don't use ice
- Cover with clean cloth
- Don't apply ointments"""
    
    else:
        response += """
General Emergency Steps:
- Ensure scene safety
- Check responsiveness
- Call for help
- Provide basic first aid
- Keep patient comfortable"""
    
    response += """

⚠️ DO NOT DELAY - CALL EMERGENCY SERVICES
This is a medical emergency. Get professional help immediately!"""
    
    state["gpt_response"] = response
    state["emergency_status"] = True
    
    return state


# ===========================
# 8. ROUTER AGENT
# ===========================
def router_agent(state: AgentState) -> str:
    """Route to appropriate agent"""
    query = state["query"].lower()
    
    # Image uploaded - route to medical image analysis
    if state.get("image_data"):
        return "medical_image_agent"
    
    # Emergency keywords - highest priority
    emergency_keywords = ["emergency", "urgent", "severe bleeding", "chest pain", 
                         "difficulty breathing", "unconscious", "heart attack", "stroke",
                         "severe injury", "poisoning", "accident"]
    
    if any(keyword in query for keyword in emergency_keywords):
        return "emergency_agent"
    
    # Doctor/specialist queries - PRIORITIZE THIS BEFORE HOSPITAL
    doctor_keywords = ["doctor", "specialist", "cardiologist", "dermatologist", 
                      "pediatrician", "gynecologist", "orthopedic", "ent specialist",
                      "psychiatrist", "dentist", "ophthalmologist", "physician",
                      "find doctor", "find specialist", "need doctor", "see doctor",
                      "consult doctor", "book doctor", "appointment"]
    
    if any(keyword in query for keyword in doctor_keywords):
        return "doctor_finder_agent"
    
    # Symptom-related queries
    symptom_keywords = ["symptom", "pain", "fever", "cough", "headache", "sick", "ill",
                       "ache", "hurt", "feeling", "diagnosis", "disease", "infection"]
    
    if any(keyword in query for keyword in symptom_keywords):
        return "symptom_checker_agent"
    
    # Hospital/clinic queries (now without "doctor" keyword conflict)
    hospital_keywords = ["hospital", "clinic", "medical center", "health center",
                        "where can i", "nearest hospital", "hospital near"]
    
    if any(keyword in query for keyword in hospital_keywords):
        return "hospital_finder_agent"
    
    # Medicine queries
    medicine_keywords = ["medicine", "medication", "drug", "pill", "tablet", "prescription",
                        "paracetamol", "ibuprofen", "antibiotic", "dose", "side effect"]
    
    if any(keyword in query for keyword in medicine_keywords):
        return "medicine_info_agent"
    
    # Default to health advisor
    return "health_advisor_agent"

# ===========================
# VOICE FUNCTIONS
# ===========================
def transcribe_audio(audio_bytes):
    """Transcribe audio using OpenAI Whisper"""
    try:
        import tempfile
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_file_path = tmp_file.name
        
        with open(tmp_file_path, "rb") as audio_file:
            transcript = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="text"
            )
        
        os.unlink(tmp_file_path)
        
        if isinstance(transcript, str):
            return transcript
        else:
            return transcript.text if hasattr(transcript, 'text') else str(transcript)
    except Exception as e:
        return f"Error transcribing audio: {str(e)}"


def text_to_speech(text: str, language: str = "english"):
    """Convert text to speech using OpenAI TTS"""
    try:
        clean_text = text.replace('**', '').replace('*', '').replace('#', '')
        clean_text = clean_text.replace('🏥', '').replace('💊', '').replace('🩺', '')
        clean_text = clean_text.replace('🚨', '').replace('⚠️', '').replace('📞', '')
        
        voice = "alloy"
        
        response = client.audio.speech.create(
            model="tts-1",
            voice=voice,
            input=clean_text[:4096]
        )
        return response.content
    except Exception as e:
        st.error(f"Error generating speech: {str(e)}")
        return None


def autoplay_audio(audio_bytes):
    """Auto-play audio in Streamlit"""
    b64 = base64.b64encode(audio_bytes).decode()
    audio_html = f"""
    <audio autoplay>
        <source src="data:audio/mp3;base64,{b64}" type="audio/mp3">
    </audio>
    """
    st.markdown(audio_html, unsafe_allow_html=True)


# ===========================
# BUILD LANGGRAPH
# ===========================
@st.cache_resource
def build_health_agent_graph():
    """Build the LangGraph workflow"""
    workflow = StateGraph(AgentState)
    
    # Add all agent nodes
    workflow.add_node("language_agent", language_agent)
    workflow.add_node("symptom_checker_agent", symptom_checker_agent)
    workflow.add_node("hospital_finder_agent", hospital_finder_agent)
    workflow.add_node("medicine_info_agent", medicine_info_agent)
    workflow.add_node("medical_image_agent", medical_image_agent)
    workflow.add_node("health_advisor_agent", health_advisor_agent)
    workflow.add_node("doctor_finder_agent", doctor_finder_agent)
    workflow.add_node("emergency_agent", emergency_agent)
    workflow.add_node("router", lambda x: x)
    workflow.add_node("translator", translate_response)
    
    # Start with language detection
    workflow.add_edge(START, "language_agent")
    workflow.add_edge("language_agent", "router")
    
    def route_from_router(state: AgentState) -> str:
        return router_agent(state)
    
    workflow.add_conditional_edges(
        "router",
        route_from_router,
        {
            "symptom_checker_agent": "symptom_checker_agent",
            "hospital_finder_agent": "hospital_finder_agent",
            "medicine_info_agent": "medicine_info_agent",
            "medical_image_agent": "medical_image_agent",
            "health_advisor_agent": "health_advisor_agent",
            "doctor_finder_agent": "doctor_finder_agent", 
            "emergency_agent": "emergency_agent"
        }
    )
    
    # All agents go to translator before ending
    workflow.add_edge("symptom_checker_agent", "translator")
    workflow.add_edge("hospital_finder_agent", "translator")
    workflow.add_edge("medicine_info_agent", "translator")
    workflow.add_edge("medical_image_agent", "translator")
    workflow.add_edge("health_advisor_agent", "translator")
    workflow.add_edge("doctor_finder_agent", "translator")
    workflow.add_edge("emergency_agent", "translator")
    workflow.add_edge("translator", END)
    
    return workflow.compile()


# ===========================
# STREAMLIT INTERFACE
# ===========================
def main():
    # Initialize session state
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "graph" not in st.session_state:
        st.session_state.graph = build_health_agent_graph()
    
    if "audio_cache" not in st.session_state:
        st.session_state.audio_cache = {}
    
    # Sidebar Configuration
    with st.sidebar:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #00b4d8 0%, #0077b6 100%); 
                    padding: 20px; border-radius: 15px; margin-bottom: 20px;
                    box-shadow: 0 8px 16px rgba(0,0,0,0.1);">
            <h2 style="color: white; margin: 0; text-align: center;">⚙️ Settings</h2>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 👤 Patient Profile")
        patient_name = st.text_input("Name", value="", placeholder="Enter your name", label_visibility="collapsed")
        city = st.selectbox("City", ["Select City", "Lahore", "Karachi", "Islamabad", "Rawalpindi", "Peshawar", "Faisalabad"], index=0, label_visibility="collapsed")
        age = st.text_input("Age", value="", placeholder="Enter your age", label_visibility="collapsed")

        patient_context = {
            "name": patient_name or None,
            "city": city,
            "age": age,
        }
        
        st.divider()
        
        # Language settings
        st.markdown("### 🌍 Language Settings")
        preferred_language = st.radio(
            "Response Language",
            options=["English", "Urdu (اردو)"],
            index=0,
            help="Choose your preferred language"
        )
        language_preference = "urdu" if "Urdu" in preferred_language else "english"
        
        st.markdown("""
        <div class="info-box" style="margin-top: 10px;">
            <p style="margin: 0; font-size: 11px; color: #000;">
                💡 <b>Tip:</b> Ask in English or Urdu!<br>
                مثال: "میرے سر میں درد ہے"
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Voice settings
        st.markdown("### 🎤 Voice Settings")
        enable_voice_output = st.checkbox("Enable Voice Responses", value=False)
        
        st.divider()
        
        # Emergency Contacts
        st.markdown("### 🚨 Emergency Contacts")
        st.markdown("""
        <div class="warning-box">
            <p style="margin: 0; font-size: 12px; font-weight: bold; color: #000;">
                📞 Ambulance: 1122<br>
                📞 Edhi: 115<br>
                📞 Chippa: 1020<br>
                📞 Health Helpline: 1166
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        st.markdown("### 💬 Quick Questions")
        if st.button("🩺 Check symptoms", use_container_width=True):
            st.session_state.quick_question = "I have fever and headache"
        
        if st.button("🏥 Find hospital", use_container_width=True):
            st.session_state.quick_question = f"Find hospitals in {city}"
        
        if st.button("💊 Medicine info", use_container_width=True):
            st.session_state.quick_question = "Tell me about paracetamol"
        
        if st.button("👨‍⚕ Find Doctor", use_container_width=True):
            st.session_state.quick_question = "Find a cardiologist in Lahore"
        
        st.divider()
        
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        
        st.divider()
        st.markdown("### ℹ️ About")
        st.markdown("""
        **Pakistan Health AI** helps with:
        - 🩺 Symptom checking
        - 🏥 Hospital finder
        - 💊 Medicine information
        - 📅 Appointment booking
        - 🔬 Medical image analysis
        - 🚨 Emergency response
        - 🌍 Urdu & English support
        """)
    
    # Main Content
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #00b4d8 0%, #0077b6 100%); 
                padding: 30px; border-radius: 20px; margin-bottom: 30px;
                box-shadow: 0 10px 25px rgba(0,0,0,0.15);">
        <h1 style="color: white; margin: 0; text-align: center; font-size: 36px;">
            🏥 Pakistan Health AI Assistant
        </h1>
        <p style="color: white; margin: 10px 0 0 0; text-align: center; font-size: 16px; opacity: 0.9;">     
             Your First Stop for Smarter Care 
        </p>
        <p style="color: white; margin: 5px 0 0 0; text-align: center; font-size: 13px; opacity: 0.8;">
            Current Language: {'🇵🇰 Urdu' if language_preference == 'urdu' else '🇬🇧 English'}
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "🎤 Voice Input", "🔬 Medical Image Analysis"])
    
    # TAB 1: CHAT
    with tab1:
        # Display chat messages
        chat_container = st.container()
        with chat_container:
            for idx, message in enumerate(st.session_state.messages):
                if message["role"] == "user":
                    with st.chat_message("user", avatar="👤"):
                        st.write(message["content"])
                        if "image" in message:
                            try:
                                img_data = base64.b64decode(message["image"])
                                image = Image.open(io.BytesIO(img_data))
                                st.image(image, width=300)
                            except:
                                pass
                else:
                    with st.chat_message("assistant", avatar="🏥"):
                        agent_name = message.get("agent", "🏥 Assistant")
                        st.caption(agent_name)
                        st.write(message["content"])
                        
                        # Voice playback
                        col1, col2, col3 = st.columns([1, 1, 8])
                        with col1:
                            if st.button("🔊 Play", key=f"play_{idx}"):
                                with st.spinner("Generating audio..."):
                                    msg_language = message.get("language", "english")
                                    audio_bytes = text_to_speech(message["content"], msg_language)
                                    
                                    if audio_bytes:
                                        st.session_state.audio_cache[f"msg_{idx}"] = audio_bytes
                                        st.rerun()
                        
                        with col2:
                            if f"msg_{idx}" in st.session_state.audio_cache:
                                st.audio(st.session_state.audio_cache[f"msg_{idx}"], format="audio/mp3")
        
        # Chat input
        user_input = st.chat_input("Ask your health question... | اپنا سوال پوچھیں...")
        
        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            
            with st.spinner("🤔 Analyzing... | تجزیہ جاری ہے..."):
                initial_state: AgentState = {
                    "user_input": user_input,
                    "agent_type": "auto",
                    "query": user_input,
                    "medical_analysis": None,
                    "hospital_data": None,
                    "medicine_data": None,
                    "voice_transcript": None,
                    "gpt_response": "",
                    "spoken_response": False,
                    "history": [],
                    "patient_context": patient_context,
                    "agent_used": "",
                    "image_data": None,
                    "symptom_analysis": None,
                    "language": language_preference,
                    "original_language": "english",
                    "emergency_status": False
                }
                
                result = st.session_state.graph.invoke(initial_state)
                
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": result["gpt_response"],
                    "agent": result.get("agent_used", "🏥 Assistant"),
                    "language": result.get("language", language_preference)
                })
                
                if enable_voice_output:
                    with st.spinner("🔊 Generating voice..."):
                        tts_language = result.get("language", language_preference)
                        audio_response = text_to_speech(result["gpt_response"], tts_language)
                        if audio_response:
                            msg_idx = len(st.session_state.messages) - 1
                            st.session_state.audio_cache[f"msg_{msg_idx}"] = audio_response
            
            st.rerun()
        
        # Example questions
        if not st.session_state.messages:
            st.markdown("---")
            st.markdown("### 💡 Example Questions | مثال کے سوالات:")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown("""
                <div class="fancy-card">
                    <h4 style="color: #666;">🩺 Symptoms</h4>
                    <ul style="font-size: 14px; color: #000;">
                        <li>I have fever and cough</li>
                        <li>Headache for 2 days</li>
                        <li>Stomach pain after eating</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("""
                <div class="fancy-card">
                    <h4 style="color: #666;">🏥 Hospitals</h4>
                    <ul style="font-size: 14px; color: #000;">
                        <li>Find hospitals in Lahore</li>
                        <li>Emergency near me</li>
                        <li>Book appointment</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                st.markdown("""
                <div class="fancy-card">
                    <h4 style="color: #666;">💊 Medicines</h4>
                    <ul style="font-size: 14px; color: #000;">
                        <li>Paracetamol dosage</li>
                        <li>Medicine for fever</li>
                        <li>Side effects of ibuprofen</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
    # TAB 2: VOICE INPUT
    # TAB 2: VOICE INPUT
    with tab2:
        st.markdown("""
        <div class="info-box">
            <p style="margin: 0; font-size: 14px; color: #1a1a1a;">
                <b>🎤 Voice Input</b><br>
                Record or upload audio to ask your health questions
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        col_record, col_upload = st.columns([1, 1])
        
        with col_record:
            st.markdown("**🎙️ Quick Record**")
            audio_bytes = audio_recorder(
                text="",
                recording_color="#e74c3c",
                neutral_color="#00b4d8",
                icon_name="microphone",
                icon_size="1x",
                key="audio_recorder"
            )
            
            if audio_bytes:
                st.audio(audio_bytes, format="audio/wav")
                
                if st.button("▶️ Process", key="process_recording", type="primary"):
                    with st.spinner("Transcribing..."):
                        transcript = transcribe_audio(audio_bytes)
                        
                        if transcript and not transcript.startswith("Error"):
                            st.success(f"✅ {transcript}")
                            
                            with st.spinner("Processing..."):
                                initial_state: AgentState = {
                                    "user_input": transcript,
                                    "agent_type": "auto",
                                    "query": transcript,
                                    "medical_analysis": None,
                                    "hospital_data": None,
                                    "medicine_data": None,
                                    "voice_transcript": transcript,
                                    "gpt_response": "",
                                    "spoken_response": False,
                                    "history": [],
                                    "patient_context": patient_context,
                                    "agent_used": "",
                                    "image_data": None,
                                    "symptom_analysis": None,
                                    "language": language_preference,
                                    "original_language": "english",
                                    "emergency_status": False
                                }
                                
                                result = st.session_state.graph.invoke(initial_state)
                                
                                st.markdown("---")
                                st.markdown("### 🏥 Response:")
                                st.info(f"**Agent:** {result.get('agent_used')}")
                                st.write(result["gpt_response"])
                                
                                with st.spinner("Generating voice..."):
                                    audio_response = text_to_speech(result["gpt_response"], result.get("language", language_preference))
                                    if audio_response:
                                        st.audio(audio_response, format="audio/mp3")
                        else:
                            st.error(transcript)
        
        with col_upload:
            st.markdown("**📁 Upload Audio**")
            audio_file = st.file_uploader("Upload audio file", type=["wav", "mp3", "m4a"], key="audio_uploader", label_visibility="collapsed")
            
            if audio_file:
                st.audio(audio_file)
                
                if st.button("▶️ Transcribe", key="process_upload", type="primary"):
                    audio_bytes_file = audio_file.read()
                    
                    with st.spinner("Transcribing..."):
                        transcript = transcribe_audio(audio_bytes_file)
                        
                        if transcript and not transcript.startswith("Error"):
                            st.success(f"✅ {transcript}")
                            
                            with st.spinner("Processing..."):
                                initial_state: AgentState = {
                                    "user_input": transcript,
                                    "agent_type": "auto",
                                    "query": transcript,
                                    "medical_analysis": None,
                                    "hospital_data": None,
                                    "medicine_data": None,
                                    "voice_transcript": transcript,
                                    "gpt_response": "",
                                    "spoken_response": False,
                                    "history": [],
                                    "patient_context": patient_context,
                                    "agent_used": "",
                                    "image_data": None,
                                    "symptom_analysis": None,
                                    "language": language_preference,
                                    "original_language": "english",
                                    "emergency_status": False
                                }
                                
                                result = st.session_state.graph.invoke(initial_state)
                                
                                st.markdown("---")
                                st.write(result["gpt_response"])
                        else:
                            st.error(transcript)
    
    # TAB 3: MEDICAL IMAGE
    with tab3:
        st.markdown("""
        <div class="info-box">
            <p style="margin: 0; font-size: 14px; color: #1a1a1a;">
                <b>🔬 Medical Image Analysis</b><br>
                Upload images of skin conditions, wounds, rashes, etc.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        col_up, col_prev = st.columns([1, 1])
        
        with col_up:
            st.markdown("**📤 Upload Image**")
            uploaded_image = st.file_uploader("Upload medical image", type=["jpg", "jpeg", "png"], key="medical_image", label_visibility="collapsed")
        
        with col_prev:
            st.markdown("**👁️ Preview**")
            if uploaded_image:
                image = Image.open(uploaded_image)
                st.image(image, use_column_width=True)
            else:
                st.markdown('<div class="placeholder-box"><p style="font-size: 40px; margin: 0;">📷</p></div>', unsafe_allow_html=True)
        
        if uploaded_image and st.button("✨ Analyze Image", type="primary", use_container_width=True):
            buffered = io.BytesIO()
            image.save(buffered, format="JPEG")
            img_base64 = base64.b64encode(buffered.getvalue()).decode()
            
            with st.spinner("Analyzing medical image..."):
                initial_state: AgentState = {
                    "user_input": "medical image analysis",
                    "agent_type": "medical_image",
                    "query": "analyze medical condition",
                    "medical_analysis": None,
                    "hospital_data": None,
                    "medicine_data": None,
                    "voice_transcript": None,
                    "gpt_response": "",
                    "spoken_response": False,
                    "history": [],
                    "patient_context": patient_context,
                    "agent_used": "",
                    "image_data": img_base64,
                    "symptom_analysis": None,
                    "language": language_preference,
                    "original_language": "english",
                    "emergency_status": False
                }
                
                result = st.session_state.graph.invoke(initial_state)
                
                st.markdown("---")
                st.markdown("### 🔬 Analysis Results")
                st.success("✅ Analysis complete!")
                st.markdown(result["gpt_response"])
    
    # Handle quick questions
    if "quick_question" in st.session_state:
        user_input = st.session_state.quick_question
        del st.session_state.quick_question
        
        st.session_state.messages.append({"role": "user", "content": user_input})
        
        with st.spinner("Processing..."):
            initial_state: AgentState = {
                "user_input": user_input,
                "agent_type": "auto",
                "query": user_input,
                "medical_analysis": None,
                "hospital_data": None,
                "medicine_data": None,
                "voice_transcript": None,
                "gpt_response": "",
                "spoken_response": False,
                "history": [],
                "patient_context": patient_context,
                "agent_used": "",
                "image_data": None,
                "symptom_analysis": None,
                "language": language_preference,
                "original_language": "english",
                "emergency_status": False
            }
            
            result = st.session_state.graph.invoke(initial_state)
            
            st.session_state.messages.append({
                "role": "assistant", 
                "content": result["gpt_response"],
                "agent": result.get("agent_used"),
                "language": result.get("language", language_preference)
            })
        
        st.rerun()


if __name__ == "__main__":
    main()