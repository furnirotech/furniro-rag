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
        formatTables(bubble);
        if (bubble.querySelector('.table-cards')) message.classList.add('has-table-cards');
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

function formatTables(container) {
    container.querySelectorAll('table').forEach((table) => {
        if (table.parentElement.closest('table')) return;

        const headers = table.tHead?.rows.length === 1
            ? Array.from(table.tHead.rows[0].cells)
            : [];
        const rows = table.tBodies.length === 1
            ? Array.from(table.tBodies[0].rows)
            : [];
        const simple = headers.length > 0 && rows.length > 0
            && !table.caption && !table.tFoot && !table.querySelector('table')
            && Array.from(table.children).every((child) =>
                child === table.tHead || child === table.tBodies[0])
            && headers.every((cell) =>
                cell.tagName === 'TH' && cell.colSpan === 1 && cell.rowSpan === 1)
            && rows.every((row) =>
                row.cells.length === headers.length
                && Array.from(row.cells).every((cell) =>
                    cell.colSpan === 1 && cell.rowSpan === 1));

        if (!simple) {
            const wrapper = document.createElement('div');
            wrapper.className = 'table-scroll';
            wrapper.tabIndex = 0;
            wrapper.setAttribute('role', 'region');
            wrapper.setAttribute('aria-label', 'Tabla desplazable');
            table.replaceWith(wrapper);
            wrapper.appendChild(table);
            return;
        }

        const headerNames = headers.map((header) => header.textContent
            .normalize('NFD').replace(/[\u0300-\u036f]/g, '').trim().toLowerCase());
        const priceIndex = headerNames.findIndex((name, index) =>
            index > 0 && /^precio(?:\b|$)/.test(name));
        const availabilityIndex = headerNames.findIndex((name, index) =>
            index > 0 && /^(?:disponibilidad|stock|existencias)(?:\b|$)/.test(name));
        const cards = document.createElement('div');
        cards.className = 'table-cards';

        rows.forEach((row) => {
            const card = document.createElement('div');
            card.className = 'table-card';
            const title = document.createElement('div');
            title.className = 'table-card-title';
            title.append(...Array.from(row.cells[0].childNodes));
            const titleLabel = document.createElement('div');
            titleLabel.className = 'table-card-label';
            if (/^(nombre(?: del producto)?|producto)$/.test(headerNames[0])) {
                titleLabel.classList.add('table-card-label-hidden');
            }
            titleLabel.append(...Array.from(headers[0].childNodes, (node) => node.cloneNode(true)));
            card.append(titleLabel, title);

            const remaining = [];
            Array.from(row.cells).slice(1).forEach((cell, offset) => {
                const index = offset + 1;
                const field = document.createElement('div');
                field.className = 'table-card-field';
                const label = document.createElement('div');
                label.className = 'table-card-label';
                if (index === priceIndex && /^precio(?:\s*\(€\))?$/.test(headerNames[index])) {
                    label.classList.add('table-card-label-hidden');
                }
                label.append(...Array.from(headers[index].childNodes, (node) => node.cloneNode(true)));
                const value = document.createElement('div');
                value.className = 'table-card-value';
                value.append(...Array.from(cell.childNodes));
                if (index === priceIndex && /\(€\)/.test(headerNames[index])
                    && value.textContent.trim() && !value.textContent.includes('€')) {
                    value.append(' €');
                }
                field.append(label, value);

                if (index === priceIndex || index === availabilityIndex) {
                    field.classList.add(index === priceIndex ? 'table-card-price' : 'table-card-availability');
                    card.appendChild(field);
                } else {
                    remaining.push(field);
                }
            });

            if (remaining.length) {
                const details = document.createElement('details');
                details.className = 'table-card-details';
                const summary = document.createElement('summary');
                const summaryLabel = document.createElement('span');
                summaryLabel.className = 'table-card-details-label';
                summaryLabel.textContent = 'Ver detalles';
                summary.appendChild(summaryLabel);
                const availability = card.querySelector('.table-card-availability');
                if (availability) summary.appendChild(availability);
                const fields = document.createElement('div');
                fields.className = 'table-card-fields';
                fields.append(...remaining);
                details.append(summary, fields);
                card.appendChild(details);
            }
            cards.appendChild(card);
        });
        table.replaceWith(cards);
    });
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
