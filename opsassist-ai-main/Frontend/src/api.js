import { API_BASE_URL, CHAT_ENDPOINT } from './config';

function authHeaders(token, extra = {}) {
  const headers = { ...extra };
  if (token) headers['Authorization'] = `Bearer ${token}`;
  return headers;
}

async function parseError(res) {
  try {
    const data = await res.json();
    if (data?.detail) return data.detail;
  } catch {
    // ignore JSON parse errors
  }
  return 'HTTP ' + res.status;
}

export async function registerUser(email, password) {
  const res = await fetch(API_BASE_URL + '/api/auth/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function loginUser(email, password) {
  const res = await fetch(API_BASE_URL + '/api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ email, password }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchMe(token) {
  const res = await fetch(API_BASE_URL + '/api/auth/me', {
    headers: authHeaders(token),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchConversations(token) {
  const res = await fetch(API_BASE_URL + '/api/conversations', {
    headers: authHeaders(token),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function createConversation(token, title = 'New Conversation') {
  const res = await fetch(API_BASE_URL + '/api/conversations', {
    method: 'POST',
    headers: authHeaders(token, { 'Content-Type': 'application/json' }),
    body: JSON.stringify({ title }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchConversationMessages(token, conversationId) {
  const res = await fetch(API_BASE_URL + `/api/conversations/${encodeURIComponent(conversationId)}/messages`, {
    headers: authHeaders(token),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

// POST /api/chat -> { answer, citations, workflow_trace, thread_id, conversation_id, pending_hitl }
export async function callChatAPI(payload, token) {
  const res = await fetch(API_BASE_URL + CHAT_ENDPOINT, {
    method: 'POST',
    headers: authHeaders(token, { 'Content-Type': 'application/json' }),
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

// POST /api/hitl/escalate -> { request_id, status, created_at }
export async function escalateToHR(payload, token) {
  const res = await fetch(API_BASE_URL + '/api/hitl/escalate', {
    method: 'POST',
    headers: authHeaders(token, { 'Content-Type': 'application/json' }),
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
