// Furni · chat del asistente de Furniro.
// API base URL - relative path, works from any host
const API_URL = '/api';
const AVATAR = 'furni.png';

// Global state
let currentSessionId = null;

// DOM elements
let chatMessages, chatInput, sendButton, newChatButton, welcome;

document.addEventListener('DOMContentLoaded', () => {
    chatMessages = document.getElementById('chatMessages');
    chatInput = document.getElementById('chatInput');
    sendButton = document.getElementById('sendButton');
    newChatButton = document.getElementById('newChatButton');
    welcome = document.getElementById('welcome');

    setupEventListeners();
    chatInput.focus();
});

function setupEventListeners() {
    sendButton.addEventListener('click', () => sendMessage());
    chatInput.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') sendMessage();
    });
    newChatButton.addEventListener('click', startNewChat);

    // Frequent questions: clicking one asks it
    document.querySelectorAll('.faq-item').forEach((button) => {
        button.addEventListener('click', () => sendMessage(button.dataset.question));
    });
}

// ------------------------------------------------------------------ chat ---

async function sendMessage(text) {
    const query = (text ?? chatInput.value).trim();
    if (!query) return;

    chatInput.value = '';
    setBusy(true);
    welcome.classList.add('compact');  // hide the FAQ once the chat starts

    addMessage(query, 'user');
    const typing = addTyping();

    try {
        const response = await fetch(`${API_URL}/query`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query: query, session_id: currentSessionId }),
        });
        if (!response.ok) throw new Error('No se ha podido obtener respuesta');

        const data = await response.json();
        if (!currentSessionId) currentSessionId = data.session_id;

        typing.remove();
        addMessage(data.answer, 'assistant', data.sources);
    } catch (error) {
        typing.remove();
        addMessage(
            'Lo siento, ahora mismo no puedo responder. Inténtalo de nuevo en unos segundos.',
            'assistant',
            null,
            true
        );
        console.error(error);
    } finally {
        setBusy(false);
        chatInput.focus();
    }
}

function setBusy(busy) {
    chatInput.disabled = busy;
    sendButton.disabled = busy;
    document.querySelectorAll('.faq-item').forEach((b) => (b.disabled = busy));
}

function addMessage(content, type, sources = null, isError = false) {
    const message = document.createElement('div');
    message.className = `message ${type}${isError ? ' error' : ''}`;

    if (type === 'assistant') {
        const avatar = document.createElement('img');
        avatar.src = AVATAR;
        avatar.alt = '';
        avatar.className = 'message-avatar';
        message.appendChild(avatar);
    }

    const body = document.createElement('div');
    body.className = 'message-body';

    const bubble = document.createElement('div');
    bubble.className = 'message-content';
    if (type === 'assistant') {
        // The answer is Markdown; sanitize it before showing it
        bubble.innerHTML = DOMPurify.sanitize(marked.parse(content));
    } else {
        bubble.textContent = content;
    }
    body.appendChild(bubble);

    /*if (sources && sources.length > 0) {
        const details = document.createElement('details');
        details.className = 'sources';
        const summary = document.createElement('summary');
        summary.textContent = 'Fuentes';
        const list = document.createElement('div');
        list.className = 'sources-content';
        list.textContent = sources.join(' · ');
        details.append(summary, list);
        body.appendChild(details);
    }*/

    message.appendChild(body);
    chatMessages.appendChild(message);
    scrollToBottom();
    return message;
}

function addTyping() {
    const message = document.createElement('div');
    message.className = 'message assistant';
    message.innerHTML = `
        <img src="${AVATAR}" alt="" class="message-avatar">
        <div class="message-body">
            <div class="message-content" aria-label="Furni está escribiendo">
                <div class="typing"><span></span><span></span><span></span></div>
            </div>
        </div>`;
    chatMessages.appendChild(message);
    scrollToBottom();
    return message;
}

function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

// -------------------------------------------------------------- new chat ---

async function startNewChat() {
    if (currentSessionId) {
        try {
            await fetch(`${API_URL}/clear-session`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ session_id: currentSessionId }),
            });
        } catch (error) {
            console.error('Error clearing session:', error);
        }
    }
    currentSessionId = null;

    // Remove the conversation but keep the welcome (Furni + FAQ)
    chatMessages.querySelectorAll('.message').forEach((m) => m.remove());
    welcome.classList.remove('compact');
    chatInput.value = '';
    setBusy(false);
    chatInput.focus();
}
