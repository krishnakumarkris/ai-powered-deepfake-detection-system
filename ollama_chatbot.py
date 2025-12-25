import os
import streamlit as st
import requests
import json
import glob
import time
from datetime import datetime

class OllamaChatbot:
    def __init__(self):
        self.knowledge_base = {}
        self.initialized = False
        self.ollama_available = False
        self.ollama_url = "http://localhost:11434/api/generate"
        
    def initialize_chatbot(self, knowledge_base_path="knowledge_base"):
        """Initialize the chatbot with knowledge base"""
        try:
            # Load knowledge base
            self._load_knowledge_base(knowledge_base_path)
            
            # Test Ollama connection with better error handling
            self.ollama_available = self._test_ollama_connection()
            
            if self.ollama_available:
                st.sidebar.success("🤖 AI Assistant: Connected & Ready!")
            else:
                st.sidebar.info("🤖 Using Enhanced Mode")
            
            self.initialized = True
            return True
                
        except Exception as e:
            st.error(f"Error initializing chatbot: {str(e)}")
            return False
    
    def _load_knowledge_base(self, knowledge_base_path):
        """Load knowledge base from markdown files"""
        # Create knowledge_base directory if it doesn't exist
        os.makedirs(knowledge_base_path, exist_ok=True)
        
        # Create some basic knowledge files if they don't exist
        self._create_default_knowledge_files(knowledge_base_path)
        
        md_files = glob.glob(os.path.join(knowledge_base_path, "**/*.md"), recursive=True)
        self.knowledge_base = {}
        
        for md_file in md_files:
            filename = os.path.basename(md_file).replace('.md', '')
            try:
                with open(md_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                    self.knowledge_base[filename] = content
            except Exception as e:
                print(f"Error loading {md_file}: {e}")
    
    def _create_default_knowledge_files(self, knowledge_base_path):
        """Create default knowledge files if they don't exist"""
        default_files = {
            "deepfake_info.md": """# Deepfake Information

## What is Deepfake?
A digitally manipulated image or video created using artificial intelligence. It replaces real faces or voices to make something look or sound genuine. Deepfakes can be used for entertainment but also for misinformation or fraud.

## Common Uses:
- Entertainment & movie effects
- Educational content
- Digital art
- Research & development
- Misuse: fake news, harassment, fraud""",

            "protection_guide.md": """# Protection Guide

## For Real Images:
- Verify source if from others
- Avoid resharing without permission
- Check for minor edits before trusting
- Save original file if needed

## For Fake Images:
- Don't share or forward
- Save all evidence
- Report immediately
- Secure accounts with 2FA
- Inform friends/family""",

            "reporting_contacts.md": """# Reporting Contacts

## Emergency Contacts:
- Cyber Crime Helpline: 1930
- National Portal: https://cybercrime.gov.in
- Women Helpline: 181
- Child Helpline: 1098

## Immediate Help:
- Local Police Cyber Cell
- Platform Support Teams
- Cyber Crime Portal Online""",

            "cybersecurity_basics.md": """# Cybersecurity Basics

## What is Cybersecurity?
Cybersecurity is the practice of protecting computer systems, networks, and data from unauthorized access, theft, or damage. It involves the use of firewalls, encryption, antivirus software, and regular updates to safeguard sensitive information.

## Common Cyber Threats:
- Phishing attacks
- Malware and ransomware
- Social engineering
- Data breaches
- Identity theft"""
        }
        
        for filename, content in default_files.items():
            filepath = os.path.join(knowledge_base_path, filename)
            if not os.path.exists(filepath):
                with open(filepath, 'w', encoding='utf-8') as f:
                    f.write(content)
    
    def _test_ollama_connection(self):
        """Test if Ollama is accessible with better timeout"""
        try:
            # Quick test with shorter timeout
            response = requests.get("http://localhost:11434/api/tags", timeout=3)
            return response.status_code == 200
        except requests.exceptions.RequestException:
            return False
    
    def _get_relevant_context(self, question):
        """Extract relevant context from knowledge base"""
        question_lower = question.lower()
        context_parts = []
        
        for doc_name, content in self.knowledge_base.items():
            content_lower = content.lower()
            score = 0
            
            # Score based on keyword matches
            keywords = question_lower.split()
            for keyword in keywords:
                if len(keyword) > 3 and keyword in content_lower:
                    score += 1
            
            if score > 0:
                # Extract relevant sentences
                sentences = content.split('.')
                relevant_sentences = []
                for sentence in sentences:
                    sentence_lower = sentence.lower()
                    if any(keyword in sentence_lower for keyword in keywords if len(keyword) > 3):
                        relevant_sentences.append(sentence.strip())
                
                if relevant_sentences:
                    context_parts.append(f"**From {doc_name.replace('_', ' ').title()}:**\n" + ". ".join(relevant_sentences[:3]) + ".")
        
        return "\n\n".join(context_parts[:2])
    
    def get_ollama_response(self, prompt, context=""):
        """Get response from Ollama with better error handling"""
        if not self.ollama_available:
            return None
        
        try:
            full_prompt = f"""You are a helpful AI assistant specialized in deepfake detection and cybersecurity. Provide clear, concise responses.

CONTEXT FROM KNOWLEDGE BASE:
{context}

USER QUESTION: {prompt}

INSTRUCTIONS:
- Keep responses focused and specific to the question
- Provide only relevant information
- Be professional but friendly
- Use bullet points when helpful
- Answer only what was asked

ANSWER:"""
            
            response = requests.post(
                self.ollama_url,
                json={
                    "model": "llama2",
                    "prompt": full_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.7,
                        "top_p": 0.9,
                        "max_tokens": 800
                    }
                },
                timeout=25
            )
            
            if response.status_code == 200:
                return response.json()["response"]
            else:
                return None
                
        except requests.exceptions.Timeout:
            return None
        except requests.exceptions.RequestException:
            return None
        except Exception:
            return None
    
    def get_response(self, question, image_result=None):
        """Get response - try Ollama first, then enhanced fallback"""
        if not self.initialized:
            return "🤖 **Initializing...** Please wait a moment."
        
        question_lower = question.lower().strip()
        
        # Handle friendly greetings
        if self._is_casual_conversation(question_lower):
            return self._get_casual_response(question_lower)
        
        # For complex questions, try Ollama first
        if self.ollama_available:
            context = self._get_relevant_context(question)
            if image_result:
                pred, confidence, scores = image_result
                context += f"\n\nRECENT IMAGE ANALYSIS:\n- Prediction: {pred}\n- Confidence: {confidence:.1%}\n- Real: {scores.get('Real', 0):.1%}\n- Fake: {scores.get('Fake', 0):.1%}"
            
            ollama_response = self.get_ollama_response(question, context)
            if ollama_response:
                return ollama_response
        
        # Fallback to enhanced responses
        return self.get_enhanced_response(question, image_result)
    
    def _is_casual_conversation(self, question_lower):
        """Check if this is casual conversation"""
        casual_keywords = [
            'hello', 'hi', 'hey', 'good morning', 'good afternoon', 'good evening',
            'how are you', "what's up", 'how do you do',
            'thank you', 'thanks', 'thankyou',
            'bye', 'goodbye', 'see you', 'talk later',
            'ok', 'okay', 'alright',
            'what can you do', 'help', 'features'
        ]
        return any(keyword in question_lower for keyword in casual_keywords)
    
    def _get_casual_response(self, question_lower):
        """Generate friendly casual responses"""
        if any(word in question_lower for word in ['hello', 'hi', 'hey']):
            return "👋 Hello! I'm your AI assistant for deepfake detection and cybersecurity. How can I help you today?"
        
        elif any(word in question_lower for word in ['how are you']):
            return "I'm doing well, thank you! Ready to help you with deepfake analysis and cybersecurity guidance. How about you?"
        
        elif any(word in question_lower for word in ['thank you', 'thanks', 'thankyou']):
            return "You're welcome! 😊 Let me know if you need any other information about deepfakes or cybersecurity."
        
        elif any(word in question_lower for word in ['bye', 'goodbye', 'see you']):
            return "👋 Goodbye! Stay safe online and remember to verify before you share!"
        
        elif any(word in question_lower for word in ['what can you do', 'help', 'features']):
            return "🤖 **I can help you with:**\n\n• Deepfake image detection analysis\n• Cybersecurity guidance and protection tips\n• Reporting procedures for fake content\n• Information about cyber threats and prevention\n• Answering questions about digital safety\n\nWhat would you like to know?"
        
        elif any(word in question_lower for word in ['who are you', 'what are you']):
            return "I'm an AI assistant specialized in deepfake detection and cybersecurity. I'm here to help you stay safe online! 🔒"
        
        else:
            return "I'm here to help with deepfake detection and cybersecurity. What would you like to know?"
    
    def get_enhanced_response(self, question, image_result=None):
        """Get enhanced response using knowledge base - SEPARATE RESPONSES for each question type"""
        question_lower = question.lower()
        
        # Handle specific questions separately with the new comprehensive responses
        
        # Understanding Deepfakes (Questions 1-4)
        if any(word in question_lower for word in ['what is deepfake', 'meaning', 'what is meant by deepfake']):
            return self._generate_deepfake_meaning_response(question, image_result)
        
        elif any(word in question_lower for word in ['identify deepfake', 'detect deepfake', 'spot deepfake', 'how can i identify']):
            return self._generate_identify_deepfake_response(question, image_result)
        
        elif any(word in question_lower for word in ['causes behind deepfake', 'why deepfake created', 'reason for deepfake']):
            return self._generate_deepfake_causes_response(question, image_result)
        
        elif any(word in question_lower for word in ['deepfake technology always harmful', 'is deepfake harmful']):
            return self._generate_deepfake_harmful_response(question, image_result)
        
        # Real Image Questions (Questions 5-10)
        elif any(word in question_lower for word in ['real image issue', 'photo detected as real', 'real photo issue']):
            return self._generate_real_image_issue_response(question, image_result)
        
        elif any(word in question_lower for word in ['what to do after real image', 'confirmed real image']):
            return self._generate_after_real_image_response(question, image_result)
        
        elif any(word in question_lower for word in ['advice for real image', 'real image advice']):
            return self._generate_real_image_advice_response(question, image_result)
        
        elif any(word in question_lower for word in ['precautions for photos', 'keep photos safe', 'protect my photos']):
            return self._generate_photo_precautions_response(question, image_result)
        
        elif any(word in question_lower for word in ['real image used for fake', 'can real image become fake']):
            return self._generate_real_to_fake_response(question, image_result)
        
        elif any(word in question_lower for word in ['report real image', 'should i report real image']):
            return self._generate_report_real_image_response(question, image_result)
        
        # Fake Image Questions (Questions 11-20)
        elif any(word in question_lower for word in ['image detected as fake', 'fake image what to do']):
            return self._generate_fake_image_response(question, image_result)
        
        elif any(word in question_lower for word in ['my fault fake image', 'is it my fault']):
            return self._generate_fake_image_fault_response(question, image_result)
        
        elif any(word in question_lower for word in ['contact for fake image', 'who to contact fake image']):
            return self._generate_fake_image_contact_response(question, image_result)
        
        elif any(word in question_lower for word in ['stop fake image spreading', 'prevent fake image spread']):
            return self._generate_stop_fake_spread_response(question, image_result)
        
        elif any(word in question_lower for word in ['immediate steps fake image', 'first steps fake image']):
            return self._generate_immediate_steps_fake_response(question, image_result)
        
        elif any(word in question_lower for word in ['cyber helplines india', 'helpline numbers']):
            return self._generate_helpline_response(question, image_result)
        
        elif any(word in question_lower for word in ['who will help immediately', 'immediate help fake image']):
            return self._generate_immediate_help_response(question, image_result)
        
        elif any(word in question_lower for word in ['protect fake image misuse', 'prevent fake image misuse']):
            return self._generate_protect_fake_misuse_response(question, image_result)
        
        elif any(word in question_lower for word in ['tell parents friends', 'should i tell someone']):
            return self._generate_tell_someone_response(question, image_result)
        
        elif any(word in question_lower for word in ['deepfakes deleted permanently', 'permanent removal deepfake']):
            return self._generate_permanent_removal_response(question, image_result)
        
        # Emotional & Mental Health Support (Questions 21-24)
        elif any(word in question_lower for word in ['feel low', 'my fault', 'blame myself']):
            return self._generate_emotional_support_response(question, image_result)
        
        elif any(word in question_lower for word in ['mentally strong', 'stay strong', 'emotional strength']):
            return self._generate_mental_strength_response(question, image_result)
        
        elif any(word in question_lower for word in ['share experience publicly', 'raise awareness']):
            return self._generate_share_experience_response(question, image_result)
        
        elif any(word in question_lower for word in ['rebuild confidence', 'regain confidence']):
            return self._generate_rebuild_confidence_response(question, image_result)
        
        # Cybersecurity Awareness (Questions 25-30)
        elif any(word in question_lower for word in ['what is cybersecurity']):
            return self._generate_cybersecurity_basics_response(question, image_result)
        
        elif any(word in question_lower for word in ['protect from online threats', 'online protection']):
            return self._generate_online_protection_response(question, image_result)
        
        elif any(word in question_lower for word in ['suspicious message', 'suspicious email']):
            return self._generate_suspicious_message_response(question, image_result)
        
        elif any(word in question_lower for word in ['what is phishing', 'avoid phishing']):
            return self._generate_phishing_response(question, image_result)
        
        elif any(word in question_lower for word in ['safe on social media', 'social media safety']):
            return self._generate_social_media_safety_response(question, image_result)
        
        elif any(word in question_lower for word in ['quick reporting important', 'why report quickly']):
            return self._generate_quick_reporting_response(question, image_result)
        
        # Deepfake Detection & Prevention (Questions 31-35)
        elif any(word in question_lower for word in ['deepfake detection tools trusted', 'trust detection tools']):
            return self._generate_detection_tools_trust_response(question, image_result)
        
        elif any(word in question_lower for word in ['how ai detect deepfakes', 'ai detection deepfakes']):
            return self._generate_ai_detection_response(question, image_result)
        
        elif any(word in question_lower for word in ['use deepfake technology safely', 'safe use deepfake']):
            return self._generate_safe_deepfake_use_response(question, image_result)
        
        elif any(word in question_lower for word in ['deepfakes legal india', 'is deepfake legal']):
            return self._generate_deepfake_legal_response(question, image_result)
        
        elif any(word in question_lower for word in ['check if video deepfake', 'verify video deepfake']):
            return self._generate_video_deepfake_check_response(question, image_result)
        
        # Practical & General Awareness (Questions 36-40)
        elif any(word in question_lower for word in ['platforms report deepfakes', 'where to report deepfakes']):
            return self._generate_report_platforms_response(question, image_result)
        
        elif any(word in question_lower for word in ['parents protect children', 'children protection deepfakes']):
            return self._generate_parents_protection_response(question, image_result)
        
        elif any(word in question_lower for word in ['prevent deepfake misuse', 'future prevention deepfakes']):
            return self._generate_prevent_misuse_future_response(question, image_result)
        
        elif any(word in question_lower for word in ['punishments creating deepfakes', 'legal punishment deepfakes']):
            return self._generate_deepfake_punishments_response(question, image_result)
        
        elif any(word in question_lower for word in ['digitally productive safe', 'stay productive safe']):
            return self._generate_digital_productivity_response(question, image_result)
        
        # Existing categories (keep your original ones)
        elif any(word in question_lower for word in ['issue', 'problem', 'concern', 'worry']) and image_result:
            pred, confidence, _ = image_result
            if pred == "Real" and confidence > 0.8:
                return self._generate_real_issue_response(question, image_result)
            else:
                return self._generate_fake_issue_response(question, image_result)
        
        elif any(word in question_lower for word in ['advice', 'suggestion', 'what should i do', 'what to do']):
            return self._generate_advice_response(question, image_result)
        
        elif any(word in question_lower for word in ['productive', 'productivity', 'stay productive']):
            return self._generate_productivity_response(question, image_result)
        
        elif any(word in question_lower for word in ['overcome', 'protective', 'protection', 'measure']):
            return self._generate_protection_response(question, image_result)
        
        elif any(word in question_lower for word in ['fake', 'manipulated', 'result is fake']):
            return self._generate_fake_comprehensive_response(question, image_result)
        
        elif any(word in question_lower for word in ['inform', 'report', 'where to inform', 'contact']):
            return self._generate_reporting_response(question, image_result)
        
        elif any(word in question_lower for word in ['leakage', 'protect photo', 'fake photo']):
            return self._generate_leakage_response(question, image_result)
        
        elif any(word in question_lower for word in ['real', 'authentic', 'result is real']):
            return self._generate_real_comprehensive_response(question, image_result)
        
        elif any(word in question_lower for word in ['percent', 'percentage', 'result']):
            return self._generate_percentage_response(question, image_result)
        
        else:
            return self._generate_general_response(question, image_result)

    # NEW RESPONSE METHODS FOR THE 40 QUESTIONS

    def _generate_deepfake_meaning_response(self, question, image_result):
        """Generate response for 'What is a deepfake?'"""
        response = "🔍 **What is a Deepfake?**\n\n"
        response += "A deepfake is a synthetic video, image, or audio created using artificial intelligence, especially deep learning models. It replaces a person's face or voice with someone else's in a highly realistic way.\n\n"
        response += "**Key Points:**\n"
        response += "• Created using AI and deep learning\n"
        response += "• Can manipulate faces, voices, and actions\n"
        response += "• Used in entertainment, education, but also misused\n"
        response += "• Requires special detection tools to identify\n\n"
        response += "**Quick Tip:** Always verify unusual content before believing or sharing it."
        return response

    def _generate_identify_deepfake_response(self, question, image_result):
        """Generate response for 'How can I identify a deepfake?'"""
        response = "🔎 **How to Identify Deepfakes**\n\n"
        response += "**Common Signs of Deepfakes:**\n"
        response += "• Unnatural blinking or eye movements\n"
        response += "• Lighting mismatches on the face\n"
        response += "• Awkward facial movements or expressions\n"
        response += "• Blurry face edges or unusual shadows\n"
        response += "• Voice not syncing properly with mouth\n"
        response += "• Inconsistent skin textures\n\n"
        response += "**Verification Steps:**\n"
        response += "• Use reverse image search tools\n"
        response += "• Try deepfake detection software\n"
        response += "• Check multiple sources\n"
        response += "• Look for official verification\n\n"
        response += "**Remember:** If something feels off, it probably is. Trust your instincts!"
        return response

    def _generate_deepfake_causes_response(self, question, image_result):
        """Generate response for 'What causes deepfake creation?'"""
        response = "🛠️ **Causes Behind Deepfake Creation**\n\n"
        response += "**Primary Causes:**\n"
        response += "• Advanced AI tools like GANs (Generative Adversarial Networks)\n"
        response += "• Easy access to deepfake creation software\n"
        response += "• Publicly available personal images and videos\n"
        response += "• Weak privacy settings on social media\n\n"
        response += "**Motivations for Misuse:**\n"
        response += "• Revenge or harassment\n"
        response += "• Defamation and character assassination\n"
        response += "• Financial scams and fraud\n"
        response += "• Political misinformation\n"
        response += "• Entertainment without consent\n\n"
        response += "**Prevention:** Raising awareness and being cautious online can help prevent misuse."
        return response

    def _generate_deepfake_harmful_response(self, question, image_result):
        """Generate response for 'Is deepfake technology always harmful?'"""
        response = "⚖️ **Deepfake Technology: Good vs Bad**\n\n"
        response += "**Positive Uses:**\n"
        response += "• Movie special effects and dubbing\n"
        response += "• Educational content and historical recreations\n"
        response += "• Language translation in videos\n"
        response += "• Creative art and entertainment\n"
        response += "• Medical and research applications\n\n"
        response += "**Harmful Uses:**\n"
        response += "• Non-consensual intimate content\n"
        response += "• Fake news and misinformation\n"
        response += "• Financial fraud and scams\n"
        response += "• Political manipulation\n"
        response += "• Identity theft and harassment\n\n"
        response += "**Key Insight:** The danger lies not in the technology itself, but in how people choose to use it. Strict regulations and ethical guidelines ensure responsible application."
        return response

    def _generate_real_image_issue_response(self, question, image_result):
        """Generate response for 'My photo is detected as real. Is there any issue?'"""
        response = "✅ **Real Image Detected - No Immediate Issue**\n\n"
        response += "If your image is real, there's nothing to worry about — it means no manipulation has been detected.\n\n"
        response += "**However, Stay Cautious:**\n"
        response += "• Avoid posting too many personal pictures publicly\n"
        response += "• Check your privacy settings regularly\n"
        response += "• Be mindful of what you share online\n"
        response += "• Stay digitally aware and informed\n\n"
        response += "**Quick Tip:** Real images can still be misused, so always practice good digital hygiene."
        return response

    def _generate_after_real_image_response(self, question, image_result):
        """Generate response for 'What to do after confirming my image is real?'"""
        response = "💾 **After Real Image Confirmation**\n\n"
        response += "**Recommended Actions:**\n"
        response += "• Save your original image securely\n"
        response += "• Avoid sharing it widely on unverified platforms\n"
        response += "• Continue using privacy tools and security features\n"
        response += "• Regularly monitor for any misuse of your content\n"
        response += "• Keep backups of important original files\n\n"
        response += "**Security Measures:**\n"
        response += "• Enable two-factor authentication\n"
        response += "• Use strong, unique passwords\n"
        response += "• Review social media privacy settings monthly\n"
        response += "• Be selective about photo sharing"
        return response

    def _generate_real_image_advice_response(self, question, image_result):
        """Generate response for 'What advice for a real image result?'"""
        response = "🛡️ **Safety Advice for Real Images**\n\n"
        response += "A real image result means your photo hasn't been altered, but you should still follow safe internet habits:\n\n"
        response += "**Essential Practices:**\n"
        response += "• Watermark important personal images\n"
        response += "• Limit social media visibility and audience\n"
        response += "• Enable two-factor authentication on all accounts\n"
        response += "• Think twice before posting anything online\n"
        response += "• Regularly review tagged photos and posts\n\n"
        response += "**Important:** Once shared, content can be easily copied and misused. Prevention is better than cure!"
        return response

    def _generate_photo_precautions_response(self, question, image_result):
        """Generate response for 'What precautions to keep photos safe?'"""
        response = "🔒 **Photo Safety Precautions**\n\n"
        response += "**Protection Strategies:**\n"
        response += "• Use strict privacy filters on social media\n"
        response += "• Keep social media accounts private\n"
        response += "• Avoid posting high-quality close-up photos publicly\n"
        response += "• Add visible watermarks to important images\n"
        response += "• Use reverse image searches occasionally\n"
        response += "• Don't upload personal data on unknown websites\n\n"
        response += "**Smart Sharing Habits:**\n"
        response += "• Share photos only with trusted people\n"
        response += "• Avoid location tagging in personal photos\n"
        response += "• Be cautious with cloud storage settings\n"
        response += "• Regularly update privacy preferences"
        return response

    def _generate_real_to_fake_response(self, question, image_result):
        """Generate response for 'Can a real image be used to make a fake one?'"""
        response = "⚠️ **Real Images Can Become Fake**\n\n"
        response += "Yes, that's definitely possible. If someone downloads your real image, they can:\n\n"
        response += "**Potential Misuses:**\n"
        response += "• Edit or manipulate it using AI tools\n"
        response += "• Create animations or videos from static images\n"
        response += "• Combine with other content maliciously\n"
        response += "• Use it for identity theft or fraud\n\n"
        response += "**Protection Measures:**\n"
        response += "• Always share content responsibly\n"
        response += "• Use secure, verified online platforms\n"
        response += "• Be aware of your digital presence\n"
        response += "• Take immediate action if photos are used without permission\n\n"
        response += "**Stay Vigilant:** Monitor how your images appear online regularly."
        return response

    def _generate_report_real_image_response(self, question, image_result):
        """Generate response for 'Should I report even if my image is real?'"""
        response = "📝 **Reporting Real Images - When and Why**\n\n"
        response += "**Yes, report if:**\n"
        response += "• You suspect potential future misuse\n"
        response += "• The image appears in suspicious contexts\n"
        response += "• You notice unusual activity around your photos\n"
        response += "• Someone threatens to misuse your images\n\n"
        response += "**Reporting Benefits:**\n"
        response += "• Helps authorities track potential misuse early\n"
        response += "• Creates a record for future reference\n"
        response += "• Deters potential offenders\n"
        response += "• Provides legal protection\n\n"
        response += "**Where to Report:**\n"
        response += "• https://cybercrime.gov.in\n"
        response += "• Cyber Helpline: 1930\n"
        response += "• Local cyber police station\n\n"
        response += "**Remember:** Being proactive is the best form of digital safety."
        return response

    def _generate_fake_image_response(self, question, image_result):
        """Generate response for 'My image was detected as fake. What to do?'"""
        response = "🆘 **Immediate Response to Fake Image**\n\n"
        response += "**First Steps - Don't Panic:**\n"
        response += "1. Save evidence (screenshots, URLs, timestamps)\n"
        response += "2. Report to Cyber Crime Portal: cybercrime.gov.in\n"
        response += "3. Contact your nearest cyber police\n"
        response += "4. Avoid interacting with people spreading it\n"
        response += "5. Inform trusted family or friends for support\n\n"
        response += "**Evidence Collection:**\n"
        response += "• Capture full screenshots with URLs\n"
        response += "• Note exact dates and times\n"
        response += "• Save any related messages or comments\n"
        response += "• Document all platforms where it appears\n\n"
        response += "**Key Message:** Quick reporting can prevent further damage and help identify the offender."
        return response

    def _generate_fake_image_fault_response(self, question, image_result):
        """Generate response for 'Is it my fault if a fake image of me is online?'"""
        response = "💚 **You Are Not to Blame**\n\n"
        response += "**Absolutely not.** You are a victim of cybercrime, not the cause.\n\n"
        response += "**Important Truths:**\n"
        response += "• Deepfake misuse is an intentional act by someone else\n"
        response += "• You didn't consent to this manipulation\n"
        response += "• The offender is solely responsible\n"
        response += "• Many victims feel this way initially\n\n"
        response += "**What to Focus On:**\n"
        response += "• Reporting the crime properly\n"
        response += "• Getting emotional support\n"
        response += "• Legal action against the offender\n"
        response += "• Your mental well-being\n\n"
        response += "**Remember:** Law enforcement is there to support and protect victims like you."
        return response

    def _generate_fake_image_contact_response(self, question, image_result):
        """Generate response for 'Who should I contact for fake image?'"""
        response = "📞 **Immediate Contacts for Fake Images**\n\n"
        response += "**Primary Contacts:**\n"
        response += "• National Cyber Crime Reporting Portal: cybercrime.gov.in\n"
        response += "• Cyber Helpline: 1930 (24/7 availability)\n"
        response += "• Local Cyber Police Station\n\n"
        response += "**Platform Reporting:**\n"
        response += "• Report directly to social media platforms\n"
        response += "• Use 'Report Abuse' features\n"
        response += "• Contact platform support teams\n\n"
        response += "**Required Information:**\n"
        response += "• Your contact details\n"
        response += "• Complete incident description\n"
        response += "• All digital evidence collected\n"
        response += "• Platform details and timestamps\n\n"
        response += "**Pro Tip:** For faster results, visit your local Cyber Police Station with all evidence."
        return response

    def _generate_stop_fake_spread_response(self, question, image_result):
        """Generate response for 'How to stop fake image from spreading?'"""
        response = "🛑 **Stopping Fake Image Spread**\n\n"
        response += "**Immediate Actions:**\n"
        response += "• Avoid sharing or responding to the image\n"
        response += "• Report and block distributing accounts\n"
        response += "• Request platform removal under 'report abuse'\n"
        response += "• Ask friends not to engage or share\n\n"
        response += "**Legal Measures:**\n"
        response += "• Legal help for removal requests\n"
        response += "• 'Cease and desist' notices\n"
        response += "• Court orders for content removal\n"
        response += "• Police assistance for rapid takedowns\n\n"
        response += "**Key Strategy:** The faster you act, the better your protection against widespread sharing."
        return response

    def _generate_immediate_steps_fake_response(self, question, image_result):
        """Generate response for 'What are immediate steps after finding fake image?'"""
        response = "🚨 **Immediate Action Plan**\n\n"
        response += "**Step-by-Step Guide:**\n"
        response += "1. **Evidence Collection**: Screenshots with URLs and timestamps\n"
        response += "2. **Official Reporting**: cybercrime.gov.in or 1930 helpline\n"
        response += "3. **Local Authorities**: Contact nearest cyber cell\n"
        response += "4. **Account Security**: Change passwords if needed\n"
        response += "5. **Support System**: Inform trusted contacts\n"
        response += "6. **Platform Reporting**: Report on all relevant platforms\n\n"
        response += "**Priority Order:**\n"
        response += "• Evidence preservation first\n"
        response += "• Official reporting second\n"
        response += "• Emotional support third\n"
        response += "• Long-term prevention last\n\n"
        response += "**Success Factors:** Mental calmness and timely reporting are key to resolution."
        return response

    def _generate_helpline_response(self, question, image_result):
        """Generate response for 'What are the main cyber helplines in India?'"""
        response = "🆘 **Cyber Helplines in India**\n\n"
        response += "**24/7 Emergency Contacts:**\n"
        response += "• Cyber Crime Helpline: **1930**\n"
        response += "• National Portal: **https://cybercrime.gov.in**\n"
        response += "• Police Emergency: **100**\n"
        response += "• Women Helpline: **1091** and **181**\n"
        response += "• Child Helpline: **1098**\n\n"
        response += "**Additional Support:**\n"
        response += "• Mental Health Support: 080-46110007 (NIMHANS)\n"
        response += "• Cyber Peace Foundation\n"
        response += "• Local Police Cyber Cells\n"
        response += "• Legal aid services\n\n"
        response += "**Pro Tip:** Save these numbers in your phone contacts for emergency access."
        return response

    def _generate_immediate_help_response(self, question, image_result):
        """Generate response for 'Who will help me immediately after reporting?'"""
        response = "👮 **Immediate Help Providers**\n\n"
        response += "**After Reporting, These Teams Act:**\n"
        response += "• Local cyber police verification teams\n"
        response += "• IT investigation and forensic experts\n"
        response += "• Social media platform support teams\n"
        response += "• Cyber crime portal response units\n\n"
        response += "**Their Actions Include:**\n"
        response += "• Content removal and takedown\n"
        response += "• Offender identification\n"
        response += "• Evidence collection and preservation\n"
        response += "• Victim support and guidance\n\n"
        response += "**Additional Support:**\n"
        response += "• NGOs supporting digital harassment victims\n"
        response += "• Legal aid organizations\n"
        response += "• Mental health professionals\n"
        response += "• Community support groups\n\n"
        response += "**Cooperation:** Social media platforms cooperate quickly in removing harmful deepfakes."
        return response

    def _generate_protect_fake_misuse_response(self, question, image_result):
        """Generate response for 'How to protect fake image from further misuse?'"""
        response = "🛡️ **Protecting Against Further Misuse**\n\n"
        response += "**Preventive Actions:**\n"
        response += "• Avoid reposting or downloading the fake content\n"
        response += "• File removal requests on all platforms\n"
        response += "• Update account security and passwords\n"
        response += "• Use watermarking for future content\n"
        response += "• Set up facial recognition alerts\n\n"
        response += "**Professional Help:**\n"
        response += "• Legal teams for permanent solutions\n"
        response += "• Cybersecurity experts for digital protection\n"
        response += "• Online reputation management services\n"
        response += "• Digital forensics for evidence preservation\n\n"
        response += "**Long-term Strategy:** Comprehensive approach ensures such misuse stops permanently."
        return response

    def _generate_tell_someone_response(self, question, image_result):
        """Generate response for 'Should I tell my parents or friends?'"""
        response = "💬 **Sharing with Trusted People**\n\n"
        response += "**Yes, you definitely should.** Here's why:\n\n"
        response += "**Benefits of Sharing:**\n"
        response += "• Emotional support and strength\n"
        response += "• Practical help with reporting\n"
        response += "• Faster resolution with collective effort\n"
        response += "• Reduced stress and isolation\n"
        response += "• Better decision-making support\n\n"
        response += "**What to Avoid:**\n"
        response += "• Hiding due to shame or fear\n"
        response += "• Isolating yourself emotionally\n"
        response += "• Delaying necessary actions\n"
        response += "• Facing everything alone\n\n"
        response += "**Remember:** You're not alone, and support from family and friends can significantly strengthen your response and recovery."
        return response

    def _generate_permanent_removal_response(self, question, image_result):
        """Generate response for 'Can deepfakes be deleted permanently?'"""
        response = "🗑️ **Permanent Deepfake Removal**\n\n"
        response += "**Yes, deepfakes can be removed permanently through:**\n\n"
        response += "**Official Channels:**\n"
        response += "• Social media platform compliance teams\n"
        response += "• Legal takedown requests\n"
        response += "• Police and cyber cell interventions\n"
        response += "• Court orders for content removal\n\n"
        response += "**Legal Framework:**\n"
        response += "• IT Act provisions for content removal\n"
        response += "• Platform terms of service violations\n"
        response += "• Copyright and privacy laws\n"
        response += "• Defamation and harassment statutes\n\n"
        response += "**Important Note:** While removal is possible, prevention and awareness remain the strongest defenses against deepfake misuse."
        return response

    def _generate_emotional_support_response(self, question, image_result):
        """Generate response for emotional support questions"""
        response = "💚 **Emotional Support Guidance**\n\n"
        response += "**You Are Not to Blame**\n"
        response += "Feeling upset is natural, but remember: deepfake crimes are digital manipulations committed without your consent.\n\n"
        response += "**Coping Strategies:**\n"
        response += "• Talk to family, friends, or a counselor\n"
        response += "• Don't isolate yourself emotionally\n"
        response += "• Remember this is a crime against you\n"
        response += "• Focus on your strengths and support system\n\n"
        response += "**Professional Help:**\n"
        response += "• Mental health helplines\n"
        response += "• Counseling services\n"
        response += "• Support groups for cybercrime victims\n"
        response += "• Legal and emotional guidance centers\n\n"
        response += "**Key Message:** You are a victim of a cybercrime, not the cause of it. Healing begins with support and proper action."
        return response

    def _generate_mental_strength_response(self, question, image_result):
        """Generate response for mental strength questions"""
        response = "💪 **Building Mental Strength**\n\n"
        response += "**Strategies to Stay Strong:**\n"
        response += "• Stay close to supportive people\n"
        response += "• Avoid reading harmful comments online\n"
        response += "• Take short digital breaks when needed\n"
        response += "• Focus on your well-being and hobbies\n"
        response += "• Practice mindfulness and relaxation\n\n"
        response += "**Remember:**\n"
        response += "• Legal and technical systems protect you\n"
        response += "• Healing takes time but confidence returns\n"
        response += "• Each day gets easier with support\n"
        response += "• You have the strength to overcome this\n\n"
        response += "**Daily Practices:** Regular self-care and positive activities rebuild inner strength gradually."
        return response

    def _generate_share_experience_response(self, question, image_result):
        """Generate response for sharing experience questions"""
        response = "📢 **Sharing Your Experience**\n\n"
        response += "**If you feel safe, sharing can help:**\n"
        response += "• Inspire others to stay alert\n"
        response += "• Raise awareness about deepfake dangers\n"
        response += "• Create community support\n"
        response += "• Encourage preventive measures\n\n"
        response += "**Safety Precautions:**\n"
        response += "• Don't share personal identifying details\n"
        response += "• Use verified channels and platforms\n"
        response += "• Consider anonymous sharing options\n"
        response += "• Consult with support organizations\n\n"
        response += "**Appropriate Platforms:**\n"
        response += "• Awareness programs and workshops\n"
        response += "• Verified media interviews\n"
        response += "• Educational institutions\n"
        response += "• Community safety initiatives\n\n"
        response += "**Your story has power to protect others when shared responsibly.**"
        return response

    def _generate_rebuild_confidence_response(self, question, image_result):
        """Generate response for rebuilding confidence questions"""
        response = "🌟 **Rebuilding Confidence**\n\n"
        response += "**Recovery Strategies:**\n"
        response += "• Focus on activities you love and enjoy\n"
        response += "• Surround yourself with positive, supportive people\n"
        response += "• Engage in creative or educational pursuits\n"
        response += "• Practice self-care and self-compassion\n"
        response += "• Set small, achievable daily goals\n\n"
        response += "**Growth Mindset:**\n"
        response += "• Many have faced similar situations and recovered\n"
        response += "• Each challenge makes you stronger\n"
        response += "• Confidence grows when you take back control\n"
        response += "• This experience doesn't define your worth\n\n"
        response += "**Professional Support:** Consider counseling or support groups for additional guidance in your recovery journey."
        return response

    def _generate_cybersecurity_basics_response(self, question, image_result):
        """Generate response for cybersecurity basics"""
        response = "🔐 **Cybersecurity Basics**\n\n"
        response += "**What is Cybersecurity?**\n"
        response += "Cybersecurity is the defense of computers, networks, and data from digital threats. It includes firewalls, encryption, and awareness to prevent unauthorized access.\n\n"
        response += "**Key Components:**\n"
        response += "• **Protection**: Safeguarding systems and data\n"
        response += "• **Detection**: Identifying security breaches\n"
        response += "• **Response**: Taking action during incidents\n"
        response += "• **Recovery**: Restoring systems after attacks\n\n"
        response += "**Why It Matters:**\n"
        response += "In today's digital world, cybersecurity ensures our personal information, financial data, and privacy remain safe from hackers and cybercriminals."
        return response

    def _generate_online_protection_response(self, question, image_result):
        """Generate response for online protection"""
        response = "🛡️ **Online Protection Guide**\n\n"
        response += "**Essential Protection Measures:**\n"
        response += "• Use strong, unique passwords for each account\n"
        response += "• Change passwords regularly (every 3-6 months)\n"
        response += "• Enable two-factor authentication everywhere\n"
        response += "• Avoid suspicious links and attachments\n"
        response += "• Keep software and systems updated\n"
        response += "• Use reliable antivirus and anti-malware\n"
        response += "• Always verify before sharing personal information\n\n"
        response += "**Smart Habits:**\n"
        response += "• Regular security checkups\n"
        response += "• Monitoring account activities\n"
        response += "• Being cautious with public Wi-Fi\n"
        response += "• Educating yourself about new threats"
        return response

    def _generate_suspicious_message_response(self, question, image_result):
        """Generate response for suspicious messages"""
        response = "📧 **Handling Suspicious Messages**\n\n"
        response += "**Immediate Actions:**\n"
        response += "• Don't click on any links or attachments\n"
        response += "• Report as spam or phishing immediately\n"
        response += "• Delete the message without responding\n"
        response += "• Never share OTPs or banking details\n"
        response += "• Verify through official channels if unsure\n\n"
        response += "**If Compromised:**\n"
        response += "• Change passwords immediately\n"
        response += "• Contact your bank or service provider\n"
        response += "• Monitor accounts for unusual activity\n"
        response += "• Run security scans on your device\n\n"
        response += "**Red Flags:**\n"
        response += "• Urgent or threatening language\n"
        response += "• Requests for personal information\n"
        response += "• Spelling and grammar errors\n"
        response += "• Unfamiliar sender addresses"
        return response

    def _generate_phishing_response(self, question, image_result):
        """Generate response for phishing questions"""
        response = "🎣 **Understanding and Avoiding Phishing**\n\n"
        response += "**What is Phishing?**\n"
        response += "Phishing is a method where attackers impersonate legitimate entities to steal your personal data through fake emails, messages, or websites.\n\n"
        response += "**Common Phishing Tactics:**\n"
        response += "• Fake login pages for popular services\n"
        response += "• Urgent security alerts requiring immediate action\n"
        response += "• Prize or lottery winning notifications\n"
        response += "• Fake job offers or interview requests\n"
        response += "• Impersonation of government agencies\n\n"
        response += "**Protection Strategies:**\n"
        response += "• Verify sender's email address carefully\n"
        response += "• Hover over links to see actual URLs\n"
        response += "• Never provide personal data through email or text\n"
        response += "• Use spam filters and security software\n"
        response += "• Report phishing attempts to your email provider\n\n"
        response += "**Reporting**: Forward phishing emails to report@phishing.gov.in"
        return response

    def _generate_social_media_safety_response(self, question, image_result):
        """Generate response for social media safety"""
        response = "📱 **Social Media Safety**\n\n"
        response += "**Essential Safety Measures:**\n"
        response += "• Keep your profiles private and restricted\n"
        response += "• Limit personal information sharing\n"
        response += "• Review and manage your followers regularly\n"
        response += "• Avoid accepting unknown friend requests\n"
        response += "• Disable auto-tagging and location sharing\n"
        response += "• Report any harassment or misuse instantly\n\n"
        response += "**Privacy Settings:**\n"
        response += "• Customize audience for each post\n"
        response += "• Review tagged photos before they appear\n"
        response += "• Limit old post visibility\n"
        response += "• Control who can contact you\n\n"
        response += "**Smart Posting:** Think twice before posting anything that could be misused or taken out of context."
        return response

    def _generate_quick_reporting_response(self, question, image_result):
        """Generate response for quick reporting importance"""
        response = "⏰ **Why Quick Reporting Matters**\n\n"
        response += "**Benefits of Immediate Reporting:**\n"
        response += "• Faster tracking and stopping of offenders\n"
        response += "• Prevents further spread of harmful content\n"
        response += "• Protects your reputation and privacy\n"
        response += "• Enables rapid content removal\n"
        response += "• Prevents additional victims\n\n"
        response += "**Consequences of Delay:**\n"
        response += "• Gives hackers more time to misuse data\n"
        response += "• Allows content to spread widely\n"
        response += "• Makes investigation more difficult\n"
        response += "• Increases emotional distress\n"
        response += "• Complicates legal proceedings\n\n"
        response += "**Golden Rule:** Report cyber incidents within the first few hours for best results and protection."
        return response

    def _generate_detection_tools_trust_response(self, question, image_result):
        """Generate response for detection tools trust"""
        response = "🔍 **Trusting Deepfake Detection Tools**\n\n"
        response += "**Yes, modern AI-powered tools are generally accurate,** though no system is perfect.\n\n"
        response += "**Tool Reliability:**\n"
        response += "• High accuracy in detecting manipulations\n"
        response += "• Continuous improvement through machine learning\n"
        response += "• Multiple verification methods available\n"
        response += "• Professional-grade tools for critical cases\n\n"
        response += "**Best Practices:**\n"
        response += "• Cross-verify with multiple detection tools\n"
        response += "• Combine AI analysis with human review\n"
        response += "• Use expert analysis for important cases\n"
        response += "• Stay updated with latest detection technology\n\n"
        response += "**Conclusion:** Human review alongside AI provides the most reliable conclusions for deepfake detection."
        return response

    def _generate_ai_detection_response(self, question, image_result):
        """Generate response for AI detection methods"""
        response = "🤖 **How AI Detects Deepfakes**\n\n"
        response += "**AI Detection Methods:**\n"
        response += "• Scans facial features and expressions\n"
        response += "• Analyzes voice tones and synchronization\n"
        response += "• Examines pixel-level inconsistencies\n"
        response += "• Checks lighting and shadow patterns\n"
        response += "• Detects unnatural movements and blinking\n\n"
        response += "**Technical Analysis:**\n"
        response += "• Machine learning pattern recognition\n"
        response += "• Digital forensics and metadata analysis\n"
        response += "• Behavioral analysis of subjects\n"
        response += "• Comparison with known deepfake signatures\n\n"
        response += "**Continuous Improvement:** These tools learn from large datasets to become more accurate over time, adapting to new deepfake creation techniques."
        return response

    def _generate_safe_deepfake_use_response(self, question, image_result):
        """Generate response for safe deepfake use"""
        response = "✅ **Safe and Ethical Deepfake Use**\n\n"
        response += "**Yes, deepfake technology can be used safely with ethical guidelines:**\n\n"
        response += "**Appropriate Uses:**\n"
        response += "• Education and training materials\n"
        response += "• Entertainment with proper consent\n"
        response += "• Creative arts and digital innovation\n"
        response += "• Historical recreations and documentaries\n"
        response += "• Language dubbing and localization\n\n"
        response += "**Ethical Requirements:**\n"
        response += "• Always obtain explicit consent\n"
        response += "• Respect privacy and copyright laws\n"
        response += "• Clearly label AI-generated content\n"
        response += "• Avoid deception or misinformation\n"
        response += "• Consider cultural and social impact\n\n"
        response += "**Legal Note:** Using deepfakes to imitate or defame others without consent is illegal and punishable by law."
        return response

    def _generate_deepfake_legal_response(self, question, image_result):
        """Generate response for deepfake legality"""
        response = "⚖️ **Deepfake Legality in India**\n\n"
        response += "**No. Creating or sharing deepfakes without consent is illegal and punishable.**\n\n"
        response += "**Legal Provisions:**\n"
        response += "• IT Act 2000 - Section 66E (Privacy violation)\n"
        response += "• Indian Penal Code - Section 499 (Defamation)\n"
        response += "• IT Act - Section 67 (Publishing obscene material)\n"
        response += "• Various state-level cyber crime laws\n\n"
        response += "**Punishments:**\n"
        response += "• Up to 3 years imprisonment\n"
        response += "• Fines up to ₹2 lakhs\n"
        response += "• Both imprisonment and fines\n"
        response += "• Additional civil liabilities\n\n"
        response += "**Reporting:** Always report deepfake crimes to ensure legal action and justice for victims."
        return response

    def _generate_video_deepfake_check_response(self, question, image_result):
        """Generate response for video deepfake checking"""
        response = "🎥 **Checking Videos for Deepfakes**\n\n"
        response += "**Methods to Verify Videos:**\n"
        response += "• Use trusted online deepfake detection tools\n"
        response += "• Look for unusual facial movements\n"
        response += "• Check voice and mouth synchronization\n"
        response += "• Examine lighting consistency\n"
        response += "• Watch for unnatural eye contact\n"
        response += "• Analyze background and context\n\n"
        response += "**Professional Verification:**\n"
        response += "• Contact cyber forensic experts\n"
        response += "• Use professional detection software\n"
        response += "• Seek legal and technical consultation\n"
        response += "• Work with platform verification teams\n\n"
        response += "**When in Doubt:** If still unsure after initial checks, always seek professional verification for important cases."
        return response

    def _generate_report_platforms_response(self, question, image_result):
        """Generate response for reporting platforms"""
        response = "📋 **Platforms for Reporting Deepfakes**\n\n"
        response += "**Official Reporting Channels:**\n"
        response += "• National Cyber Crime Portal: **cybercrime.gov.in**\n"
        response += "• Cyber Helpline: **1930**\n"
        response += "• Social Media Platform Reporting:\n"
        response += "  - Facebook Help Center\n"
        response += "  - Instagram Reporting\n"
        response += "  - Twitter Support\n"
        response += "  - YouTube Reporting\n\n"
        response += "**Required Information:**\n"
        response += "• Complete URLs and links\n"
        response += "• Screenshots with timestamps\n"
        response += "• Your contact information\n"
        response += "• Detailed incident description\n\n"
        response += "**Pro Tip:** Attach all available evidence to speed up the review and removal process."
        return response

    def _generate_parents_protection_response(self, question, image_result):
        """Generate response for parents protecting children"""
        response = "👨‍👩‍👧‍👦 **Parental Protection Guide**\n\n"
        response += "**Essential Steps for Parents:**\n"
        response += "• Educate children about online privacy early\n"
        response += "• Monitor social media usage appropriately\n"
        response += "• Use parental controls and filters\n"
        response += "• Encourage open communication about online experiences\n"
        response += "• Teach critical thinking about online content\n\n"
        response += "**Preventive Measures:**\n"
        response += "• Limit personal image sharing\n"
        response += "• Set strict privacy settings\n"
        response += "• Regular digital safety discussions\n"
        response += "• Supervise online interactions\n"
        response += "• Establish trust-based monitoring\n\n"
        response += "**Key Message:** Early awareness helps children recognize and avoid online risks, creating safer digital experiences."
        return response

    def _generate_prevent_misuse_future_response(self, question, image_result):
        """Generate response for preventing future misuse"""
        response = "🛡️ **Future Deepfake Misuse Prevention**\n\n"
        response += "**Multi-level Prevention Strategy:**\n\n"
        response += "**Legal Framework:**\n"
        response += "• Strong privacy and cyber laws\n"
        response += "• Strict enforcement and penalties\n"
        response += "• International cooperation\n"
        response += "• Regular legal updates\n\n"
        response += "**Technical Solutions:**\n"
        response += "• AI-based verification tools\n"
        response += "• Better detection systems\n"
        response += "• Digital watermarking\n"
        response += "• Authentication protocols\n\n"
        response += "**Public Awareness:**\n"
        response += "• Education programs\n"
        response += "• Media literacy initiatives\n"
        response += "• Responsible sharing practices\n"
        response += "• Community vigilance\n\n"
        response += "**Success Formula:** Technology + Awareness + Regulation = Digital Safety"
        return response

    def _generate_deepfake_punishments_response(self, question, image_result):
        """Generate response for deepfake punishments"""
        response = "⚖️ **Legal Punishments for Deepfakes**\n\n"
        response += "**In India, creating or sharing deepfakes without consent is a serious offense:**\n\n"
        response += "**Primary Laws:**\n"
        response += "• IT Act, Section 66E: Privacy violation\n"
        response += "• IPC Section 499: Defamation\n"
        response += "• IT Act, Section 67: Obscene content\n"
        response += "• Various state cyber crime regulations\n\n"
        response += "**Punishment Details:**\n"
        response += "• Up to 3 years imprisonment\n"
        response += "• Fine up to ₹2,00,000\n"
        response += "• Compensation to victims\n"
        response += "• Permanent criminal record\n\n"
        response += "**Legal Classification:** The law treats deepfake creation as invasion of privacy, defamation, and cyber harassment with serious consequences."
        return response

    def _generate_digital_productivity_response(self, question, image_result):
        """Generate response for digital productivity"""
        response = "💻 **Digital Productivity and Safety**\n\n"
        response += "**Balancing Productivity and Safety:**\n\n"
        response += "**Productive Online Activities:**\n"
        response += "• Learn new skills through online courses\n"
        response += "• Work creatively on digital projects\n"
        response += "• Stay connected with positive communities\n"
        response += "• Access educational resources\n"
        response += "• Develop professional networks\n\n"
        response += "**Safety Practices:**\n"
        response += "• Use strong, unique passwords\n"
        response += "• Maintain strict privacy settings\n"
        response += "• Avoid fake content and unsafe sites\n"
        response += "• Practice digital hygiene regularly\n"
        response += "• Stay informed about new threats\n\n"
        response += "**Success Formula:** Positive engagement + Security awareness = Balanced digital life"
        return response

    # ... (Keep all your existing response methods below this point exactly as they are)
    # I'm maintaining all your original response methods

    def _generate_real_issue_response(self, question, image_result):
        """Generate specific issue analysis response for real images"""
        if not image_result:
            return "❓ **No image analysis available.**\n\nPlease analyze an image first to discuss specific issues."
        
        pred, confidence, scores = image_result
        
        response = "✅ **Real Image Analysis**\n\n"
        response += f"✅ The image appears REAL and authentic. (Confidence: {confidence:.1%})\n\n"
        
        response += "**Is there any issue for this result?**\n"
        response += "There isn't any major issue since the image is verified as real with high accuracy. Still, even real images can be misused online, so it's always wise to stay alert. Make sure it's from a trusted source before sharing publicly. Protect your content by keeping privacy settings strong and avoiding unnecessary exposure.\n\n"
        
        response += "**Quick Tip:** Always verify the source and context before sharing any content online."
        
        return response
    
    def _generate_fake_issue_response(self, question, image_result):
        """Generate specific issue analysis response for fake images"""
        if not image_result:
            return "❓ **No image analysis available.**\n\nPlease analyze an image first to discuss specific issues."
        
        pred, confidence, scores = image_result
        
        response = "🔴 **Fake Image Analysis**\n\n"
        response += f"⚠️ The image appears FAKE or manipulated. (Confidence: {confidence:.1%})\n\n"
        
        response += "**Main Issues:**\n"
        response += "• Potential misinformation or fraud\n"
        response += "• Possible identity misuse\n"
        response += "• Digital security concerns\n\n"
        
        response += "**Recommended Actions:**\n"
        response += "• Don't share or forward the content\n"
        response += "• Report to appropriate authorities\n"
        response += "• Secure your online accounts"
        
        return response
    
    def _generate_advice_response(self, question, image_result):
        """Generate specific advice response"""
        response = "💡 **Productivity & Safety Advice**\n\n"
        
        response += "**How to be productive:**\n"
        response += "Plan your day with clear goals and take short breaks to stay focused. Avoid distractions like unnecessary scrolling or fake news online. Learn something new regularly and maintain a positive mindset. Balance work, rest, and learning to stay consistent and productive.\n\n"
        
        response += "**Digital Safety Tips:**\n"
        response += "• Verify information before sharing\n"
        response += "• Use strong, unique passwords\n"
        response += "• Enable two-factor authentication\n"
        response += "• Keep software updated\n"
        response += "• Be cautious with personal information"
        
        return response
    
    def _generate_productivity_response(self, question, image_result):
        """Generate specific productivity advice"""
        response = "🎯 **Productivity Guide**\n\n"
        
        response += "**Advice to stay productive:**\n"
        response += "Plan your day with clear goals and take short breaks to stay focused. Avoid distractions like unnecessary scrolling or fake news online. Learn something new regularly and maintain a positive mindset. Balance work, rest, and learning to stay consistent and productive.\n\n"
        
        response += "**Digital Wellness Tips:**\n"
        response += "• Set daily priorities and time limits\n"
        response += "• Take regular screen breaks\n"
        response += "• Focus on one task at a time\n"
        response += "• Stay informed but avoid information overload\n"
        response += "• Maintain work-life balance"
        
        return response
    
    def _generate_protection_response(self, question, image_result):
        """Generate specific protection measures response"""
        response = "🛡️ **Protective Measures**\n\n"
        
        response += "**How to overcome if there's any issue?**\n"
        response += "If your real content is misused or claimed as fake, don't panic. Collect evidence like screenshots or URLs and report it to the platform or cyber authorities. Avoid engaging with the person spreading false info. Awareness and prompt reporting help resolve such issues quickly.\n\n"
        
        response += "**Protective measures to take:**\n"
        response += "• Keep your social accounts private and secure with strong passwords\n"
        response += "• Use watermarks on personal images\n"
        response += "• Avoid posting sensitive media\n"
        response += "• Stay informed about AI-generated fakes\n"
        response += "• Double-check sources before sharing anything\n"
        response += "• Awareness is your best protection online"
        
        return response
    
    def _generate_fake_comprehensive_response(self, question, image_result):
        """Generate specific fake image response"""
        response = "🔴 **FAKE Image - Complete Guidance**\n\n"
        
        response += "**What to do now?**\n"
        response += "If the image is fake, don't share it further or delete it hastily. Keep a record of where it appeared, including links and screenshots. Report the incident immediately to the concerned platform or cyber authorities. Stay calm and let professionals handle the case.\n\n"
        
        response += "**Immediate measures to be taken:**\n"
        response += "• Stop the spread by informing friends and followers\n"
        response += "• Save proof like screenshots, URLs, and timestamps\n"
        response += "• Report immediately to cybercrime portal or police\n"
        response += "• Avoid engaging with offenders directly\n"
        response += "• Secure your accounts with strong passwords\n\n"
        
        response += "**Who will help us immediately?**\n"
        response += "Your local cyber police or the Cyber Helpline (1930) can respond right away. They can trace sources, remove content, and guide legal action. Social media support teams can also help in removing fake or harmful media quickly."
        
        return response
    
    def _generate_reporting_response(self, question, image_result):
        """Generate specific reporting information response"""
        response = "📞 **Reporting Information**\n\n"
        
        response += "**Where to inform to overcome the issue?**\n"
        response += "Report fake media at https://cybercrime.gov.in or call the cyber helpline at 1930. You can also contact your local cyber police for faster help. Most social platforms have a 'Report' option for such cases — use it to flag harmful content quickly.\n\n"
        
        response += "**Required information for reporting:**\n"
        response += "• Your contact details\n"
        response += "• Complete incident description\n"
        response += "• All digital evidence (screenshots, links)\n"
        response += "• Platform details and timestamps"
        
        return response
    
    def _generate_leakage_response(self, question, image_result):
        """Generate specific leakage protection response"""
        response = "🔒 **Protection from Photo Leakage**\n\n"
        
        response += "**How to protect fake photos from leakage?**\n"
        response += "Avoid downloading or resharing the fake image. Use reverse image search to find where it's posted and report those links. Request content removal from websites and platforms. Keep all evidence safe in case it's needed later for investigation.\n\n"
        
        response += "**Prevention Measures:**\n"
        response += "• Set social media to private\n"
        response += "• Disable photo downloads where possible\n"
        response += "• Use watermarks on sensitive images\n"
        response += "• Be cautious about sharing personal photos\n"
        response += "• Regularly monitor your online presence"
        
        return response
    
    def _generate_real_comprehensive_response(self, question, image_result):
        """Generate specific real image response"""
        if not image_result:
            return "✅ **Real Image Guidance**\n\n✅ The image appears REAL and authentic.\n\n**Quick Tip:** Real doesn't always mean trustworthy — always consider the source and context."
        
        pred, confidence, scores = image_result
        
        response = "✅ **REAL Image Analysis**\n\n"
        
        response += f"✅ The image appears REAL and authentic. (Confidence: {confidence:.1%})\n\n"
        
        response += "**Protection Advice:**\n"
        response += "• Verify source credibility before sharing\n"
        response += "• Keep privacy settings strong\n"
        response += "• Avoid unnecessary exposure of personal content\n"
        response += "• Use watermarks for important images\n\n"
        
        response += "**Quick Tip:** Even real images can be misused, so always be cautious about what you share online."
        
        return response
    
    def _generate_percentage_response(self, question, image_result):
        """Generate specific percentage response"""
        if not image_result:
            return "📊 **No image analysis available.**\n\nPlease analyze an image first to see percentages and results."
        
        pred, confidence, scores = image_result
        real_percent = scores.get('Real', 0) * 100
        fake_percent = scores.get('Fake', 0) * 100
        
        response = f"📈 **Image Analysis Results**\n\n"
        
        response += f"**Prediction:** {pred}\n\n"
        
        response += f"**Percentages:**\n"
        response += f"• Real: {real_percent:.1f}%\n"
        response += f"• Fake: {fake_percent:.1f}%\n"
        response += f"• Confidence: {confidence:.1%}\n\n"
        
        if pred == "Real" and real_percent >= 80:
            response += "✅ **High confidence REAL image** - No significant issues detected. The image is verified as authentic with high accuracy."
        elif pred == "Real":
            response += "✅ REAL image - Verify source for complete confidence."
        else:
            response += "⚠️ **POTENTIAL FAKE** - Immediate action recommended. Refer to fake image guidance for next steps."
        
        return response

    def _generate_general_response(self, question, image_result):
        """Generate general response for unmatched questions"""
        response = "🤖 **I'm here to help with deepfake detection and cybersecurity!**\n\n"
        
        response += "I can assist you with:\n"
        response += "• Understanding deepfakes and their detection\n"
        response += "• Analyzing image authenticity results\n"
        response += "• Cybersecurity guidance and protection\n"
        response += "• Reporting procedures and emergency contacts\n"
        response += "• Emotional support and mental health resources\n\n"
        
        response += "**Try asking me about:**\n"
        response += "• What is a deepfake?\n"
        response += "• How to identify fake images?\n"
        response += "• Cybersecurity basics\n"
        response += "• Reporting fake content\n"
        response += "• Protection measures\n\n"
        
        response += "Or ask me anything specific about your current situation!"
        
        return response

# Initialize chatbot
@st.cache_resource
def load_chatbot():
    chatbot = OllamaChatbot()
    chatbot.initialize_chatbot("knowledge_base")
    return chatbot