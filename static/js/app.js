class NRSCPlayground {
    constructor() {
        this.selectedModel = 'llama3.2-3b';
        this.chatHistory = [];
        this.isGenerating = false;
        
        this.init();
    }
    
    init() {
        this.cacheElements();
        this.attachEventListeners();
        this.selectModel(this.selectedModel);
    }
    
    cacheElements() {
        this.chatMessages = document.getElementById('chatMessages');
        this.chatInput = document.getElementById('chatInput');
        this.sendButton = document.getElementById('sendButton');
        this.modelCards = document.querySelectorAll('.model-card');
        this.clearChatBtn = document.getElementById('clearChat');
        this.selectedModelName = document.getElementById('selectedModelName');
        this.selectedModelIcon = document.getElementById('selectedModelIcon');
        this.statusIndicator = document.getElementById('statusIndicator');
        this.exampleQuestions = document.querySelectorAll('.example-question');
    }
    
    attachEventListeners() {
        // Model selection
        this.modelCards.forEach(card => {
            card.addEventListener('click', () => {
                const model = card.dataset.model;
                this.selectModel(model);
            });
        });
        
        // Send message
        this.sendButton.addEventListener('click', () => this.sendMessage());
        this.chatInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                this.sendMessage();
            }
        });
        
        // Auto-resize textarea
        this.chatInput.addEventListener('input', () => {
            this.chatInput.style.height = 'auto';
            this.chatInput.style.height = this.chatInput.scrollHeight + 'px';
        });
        
        // Clear chat
        this.clearChatBtn.addEventListener('click', () => this.clearChat());
        
        // Example questions
        this.exampleQuestions.forEach(example => {
            example.addEventListener('click', () => {
                const question = example.dataset.question;
                this.chatInput.value = question;
                this.sendMessage();
            });
        });
    }
    
    selectModel(modelKey) {
        this.selectedModel = modelKey;
        
        // Update UI
        this.modelCards.forEach(card => {
            card.classList.remove('active');
            if (card.dataset.model === modelKey) {
                card.classList.add('active');
                const icon = card.querySelector('.model-icon').textContent;
                const name = card.querySelector('.model-name').textContent;
                this.selectedModelIcon.textContent = icon;
                this.selectedModelName.textContent = name;
            }
        });
    }
    
    async sendMessage() {
        const question = this.chatInput.value.trim();
        
        if (!question || this.isGenerating) return;
        
        // Clear input
        this.chatInput.value = '';
        this.chatInput.style.height = 'auto';
        
        // Hide welcome message
        const welcomeMsg = this.chatMessages.querySelector('.welcome-message');
        if (welcomeMsg) {
            welcomeMsg.remove();
        }
        
        // Add user message
        this.addMessage('user', question);
        
        // Show loading
        const loadingId = this.showLoading();
        
        this.isGenerating = true;
        this.updateStatus('Generating...', 'warning');
        this.sendButton.disabled = true;
        
        try {
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({
                    question: question,
                    model: this.selectedModel
                })
            });
            
            const data = await response.json();
            
            // Remove loading
            this.removeLoading(loadingId);
            
            if (data.success) {
                this.addMessage('assistant', data.response, data.model);
                this.updateStatus('Ready', 'success');
            } else {
                this.addMessage('error', `Error: ${data.error}`);
                this.updateStatus('Error', 'danger');
            }
            
        } catch (error) {
            console.error('Error:', error);
            this.removeLoading(loadingId);
            this.addMessage('error', 'Failed to connect to the server. Please try again.');
            this.updateStatus('Error', 'danger');
        } finally {
            this.isGenerating = false;
            this.sendButton.disabled = false;
            setTimeout(() => {
                if (!this.isGenerating) {
                    this.updateStatus('Ready', 'success');
                }
            }, 2000);
        }
    }
    
    addMessage(role, content, model = null) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${role}`;
        
        const avatar = document.createElement('div');
        avatar.className = 'message-avatar';
        
        if (role === 'user') {
            avatar.textContent = '👤';
        } else if (role === 'assistant') {
            avatar.textContent = this.selectedModelIcon.textContent;
        } else {
            avatar.textContent = '⚠️';
        }
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        
        const header = document.createElement('div');
        header.className = 'message-header';
        
        const roleSpan = document.createElement('span');
        roleSpan.className = 'message-role';
        roleSpan.textContent = role === 'user' ? 'You' : (model || 'Assistant');
        
        const time = document.createElement('span');
        time.className = 'message-time';
        time.textContent = new Date().toLocaleTimeString();
        
        header.appendChild(roleSpan);
        header.appendChild(time);
        
        const text = document.createElement('div');
        text.className = 'message-text';
        text.textContent = content;
        
        contentDiv.appendChild(header);
        contentDiv.appendChild(text);
        
        messageDiv.appendChild(avatar);
        messageDiv.appendChild(contentDiv);
        
        this.chatMessages.appendChild(messageDiv);
        this.scrollToBottom();
        
        // Store in history
        this.chatHistory.push({ role, content, timestamp: new Date() });
    }
    
    showLoading() {
        const loadingDiv = document.createElement('div');
        const loadingId = 'loading-' + Date.now();
        loadingDiv.id = loadingId;
        loadingDiv.className = 'message assistant';
        
        loadingDiv.innerHTML = `
            <div class="message-avatar">${this.selectedModelIcon.textContent}</div>
            <div class="message-content">
                <div class="loading-message">
                    <div class="loading-dots">
                        <div class="loading-dot"></div>
                        <div class="loading-dot"></div>
                        <div class="loading-dot"></div>
                    </div>
                    <span>Thinking...</span>
                </div>
            </div>
        `;
        
        this.chatMessages.appendChild(loadingDiv);
        this.scrollToBottom();
        
        return loadingId;
    }
    
    removeLoading(loadingId) {
        const loading = document.getElementById(loadingId);
        if (loading) {
            loading.remove();
        }
    }
    
    scrollToBottom() {
        this.chatMessages.scrollTop = this.chatMessages.scrollHeight;
    }
    
    clearChat() {
        this.chatHistory = [];
        this.chatMessages.innerHTML = `
            <div class="welcome-message">
                <div class="welcome-icon">👋</div>
                <h2>Welcome to NRSC Model Playground</h2>
                <p>Ask me anything about NRSC, remote sensing, satellites, or geospatial services!</p>
                <div class="example-questions">
                    <p class="example-label">Try asking:</p>
                    <div class="example-question" data-question="What is the primary mandate of NRSC?">
                        What is the primary mandate of NRSC?
                    </div>
                    <div class="example-question" data-question="What satellites does NRSC operate?">
                        What satellites does NRSC operate?
                    </div>
                    <div class="example-question" data-question="How does NRSC support disaster management?">
                        How does NRSC support disaster management?
                    </div>
                </div>
            </div>
        `;
        
        // Reattach example question listeners
        this.exampleQuestions = document.querySelectorAll('.example-question');
        this.exampleQuestions.forEach(example => {
            example.addEventListener('click', () => {
                const question = example.dataset.question;
                this.chatInput.value = question;
                this.sendMessage();
            });
        });
    }
    
    updateStatus(text, type) {
        const statusText = this.statusIndicator.querySelector('.status-text');
        const statusDot = this.statusIndicator.querySelector('.status-dot');
        
        statusText.textContent = text;
        
        const colors = {
            success: '#10b981',
            warning: '#f59e0b',
            danger: '#ef4444'
        };
        
        statusDot.style.background = colors[type] || colors.success;
    }
}

// Initialize app
document.addEventListener('DOMContentLoaded', () => {
    new NRSCPlayground();
});