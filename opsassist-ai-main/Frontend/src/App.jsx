import React, { useEffect, useState } from 'react';
import { CheckCircle2, Lock } from 'lucide-react';
import { API_BASE_URL, CHAT_ENDPOINT, DEFAULT_QUERY } from './config';
import { SAMPLE_RESPONSE, STATIC_FILES, STATIC_WORKFLOW } from './data';
import {
  callChatAPI,
  createConversation,
  escalateToHR,
  fetchConversationMessages,
  fetchConversations,
  fetchMe,
  loginUser,
  registerUser,
} from './api';
import Header from './components/Header';
import Sidebar from './components/Sidebar';
import ChatArea from './components/ChatArea';
import RightPanel from './components/RightPanel';
import PayloadModal from './components/PayloadModal';

const TOKEN_KEY = 'opsassist_token';

function generateClientUuid() {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return 'conv-' + Date.now() + '-' + Math.random().toString(36).slice(2, 10);
}

export default function App() {
  const [demoMode, setDemoMode] = useState(false);

  // Auth state
  const [token, setToken] = useState(() => localStorage.getItem(TOKEN_KEY) || '');
  const [user, setUser] = useState(null);
  const [authMode, setAuthMode] = useState('login');
  const [authEmail, setAuthEmail] = useState('');
  const [authPassword, setAuthPassword] = useState('');
  const [authLoading, setAuthLoading] = useState(false);
  const [authError, setAuthError] = useState('');

  // Conversations & Left sidebar state
  const [conversations, setConversations] = useState([]);
  const [threadId, setThreadId] = useState(() => generateClientUuid());
  const [files] = useState(STATIC_FILES);
  const [pineconeTopK, setPineconeTopK] = useState(4);
  const [useWebSearch, setUseWebSearch] = useState(true);
  const [tavilyMaxResults, setTavilyMaxResults] = useState(3);

  // Chat state
  const [messages, setMessages] = useState([]);
  const [query, setQuery] = useState('');
  const [loading, setLoading] = useState(false);
  const [pendingHitl, setPendingHitl] = useState(null);

  // Right panel state
  const [rightTab, setRightTab] = useState('workflow');
  const [citeFilter, setCiteFilter] = useState('all');
  const [workflowSteps, setWorkflowSteps] = useState(STATIC_WORKFLOW);
  const [workflowDone, setWorkflowDone] = useState(false);
  const [citations, setCitations] = useState([]);

  // Layout & modal state
  const [showLeft, setShowLeft] = useState(() => window.innerWidth >= 1024);
  const [showRight, setShowRight] = useState(() => window.innerWidth >= 1024);
  const [showPayload, setShowPayload] = useState(false);
  const [toast, setToast] = useState('');

  const showToast = (msg) => {
    setToast(msg);
    setTimeout(() => setToast(''), 2200);
  };

  const copyText = async (text, label) => {
    try {
      await navigator.clipboard.writeText(text);
      showToast(label);
    } catch {
      showToast('Copy failed');
    }
  };

  const loadConversations = async (authToken) => {
    const data = await fetchConversations(authToken);
    setConversations(data.conversations || []);
  };

  const handleSelectConversation = async (convId) => {
    if (!token || demoMode) return;
    try {
      const data = await fetchConversationMessages(token, convId);
      const loaded = (data.messages || []).map((m) =>
        m.role === 'user'
          ? { id: m.id, role: 'user', text: m.content }
          : {
              id: m.id,
              role: 'assistant',
              answer: m.content,
              citations: m.citations || [],
              trace: m.workflow_trace || STATIC_WORKFLOW,
            }
      );
      setThreadId(convId);
      setMessages(loaded);
      setPendingHitl(data.latest_hr_request || null);
      const lastAssistant = [...loaded].reverse().find((m) => m.role === 'assistant');
      setWorkflowSteps(lastAssistant?.trace || STATIC_WORKFLOW);
      setCitations(lastAssistant?.citations || []);
      setWorkflowDone(Boolean(lastAssistant));
      showToast('Loaded conversation');
    } catch (err) {
      showToast('Failed to load conversation: ' + err.message);
    }
  };

  useEffect(() => {
    if (demoMode || !token) {
      setUser(null);
      return;
    }
    let cancelled = false;
    (async () => {
      try {
        const me = await fetchMe(token);
        if (cancelled) return;
        setUser(me);
        await loadConversations(token);
      } catch {
        if (!cancelled) {
          localStorage.removeItem(TOKEN_KEY);
          setToken('');
          setUser(null);
          setConversations([]);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [token, demoMode]);

  const handleAuthSubmit = async (e) => {
    e.preventDefault();
    setAuthError('');
    setAuthLoading(true);
    try {
      const res =
        authMode === 'login'
          ? await loginUser(authEmail, authPassword)
          : await registerUser(authEmail, authPassword);
      localStorage.setItem(TOKEN_KEY, res.access_token);
      setToken(res.access_token);
      setUser(res.user);
      setAuthPassword('');
      await loadConversations(res.access_token);
      showToast(authMode === 'login' ? 'Signed in' : 'Account created');
    } catch (err) {
      setAuthError(err.message);
    } finally {
      setAuthLoading(false);
    }
  };

  const handleLogout = () => {
    localStorage.removeItem(TOKEN_KEY);
    setToken('');
    setUser(null);
    setConversations([]);
    setMessages([]);
    setPendingHitl(null);
    setThreadId(generateClientUuid());
    setWorkflowSteps(STATIC_WORKFLOW);
    setWorkflowDone(false);
    setCitations([]);
    showToast('Signed out');
  };

  const chatPayload = {
    query: query.trim() || DEFAULT_QUERY,
    conversation_id: threadId,
    thread_id: threadId,
    use_web_search: useWebSearch,
    tavily_max_results: Number(tavilyMaxResults) || 3,
    pinecone_top_k: Number(pineconeTopK) || 4,
  };

  const handleNewChat = async () => {
    if (loading) return;
    if (!demoMode && token) {
      try {
        const conv = await createConversation(token);
        setThreadId(conv.id);
        setConversations((prev) => [conv, ...prev]);
      } catch {
        setThreadId(generateClientUuid());
      }
    } else {
      setThreadId(generateClientUuid());
    }
    setMessages([]);
    setPendingHitl(null);
    setQuery('');
    setWorkflowSteps(STATIC_WORKFLOW);
    setWorkflowDone(false);
    setCitations([]);
    setCiteFilter('all');
    setRightTab('workflow');
    showToast('Started new conversation');
  };

  const handleSend = async (overrideText) => {
    const text = (typeof overrideText === 'string' ? overrideText : query).trim();
    if (!text || loading) return;

    setLoading(true);
    setQuery('');
    setMessages((prev) => [...prev, { id: Date.now(), role: 'user', text }]);
    setRightTab('workflow');

    if (demoMode) {
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: 'assistant',
          answer: SAMPLE_RESPONSE.answer,
          citations: SAMPLE_RESPONSE.citations,
          trace: SAMPLE_RESPONSE.workflow_trace,
          latency: '1.18s',
        },
      ]);
      setWorkflowSteps(SAMPLE_RESPONSE.workflow_trace);
      setWorkflowDone(true);
      setCitations(SAMPLE_RESPONSE.citations);
      setLoading(false);
      return;
    }

    try {
      const start = performance.now();
      const data = await callChatAPI({ ...chatPayload, query: text }, token);
      const latency = ((performance.now() - start) / 1000).toFixed(2) + 's';
      const trace = data.workflow_trace || STATIC_WORKFLOW;
      const cites = data.citations || [];
      const activeId = data.conversation_id || data.thread_id || threadId;
      setThreadId(activeId);

      setMessages((prev) => [
        ...prev,
        { id: Date.now() + 1, role: 'assistant', answer: data.answer || '', citations: cites, trace, latency },
      ]);
      setPendingHitl(data.pending_hitl || null);
      setWorkflowSteps(trace);
      setWorkflowDone(true);
      setCitations(cites);
      loadConversations(token).catch(() => {});
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now() + 1,
          role: 'assistant',
          error: 'Request failed (' + err.message + '). Start FastAPI at ' + API_BASE_URL + CHAT_ENDPOINT + ' or toggle Demo Mode.',
        },
      ]);
      showToast('API Error: ' + err.message);
    }

    setLoading(false);
  };

  useEffect(() => {
    if (demoMode || !token || !threadId || pendingHitl?.status !== 'pending') {
      return;
    }
    const timer = setInterval(async () => {
      try {
        const data = await fetchConversationMessages(token, threadId);
        const latest = data.latest_hr_request || null;
        if (latest && latest.status !== 'pending') {
          const loaded = (data.messages || []).map((m) =>
            m.role === 'user'
              ? { id: m.id, role: 'user', text: m.content }
              : {
                  id: m.id,
                  role: 'assistant',
                  answer: m.content,
                  citations: m.citations || [],
                  trace: m.workflow_trace || STATIC_WORKFLOW,
                }
          );
          setMessages(loaded);
          setPendingHitl(latest);
          showToast(`HR decision received: ${latest.status}`);
        }
      } catch {
        // Keep polling silently on transient errors
      }
    }, 5000);
    return () => clearInterval(timer);
  }, [demoMode, token, threadId, pendingHitl]);

  const handleEscalateToHR = async (msg) => {
    if (demoMode || !token) {
      showToast('Sign in with Live API mode to escalate to HR');
      return;
    }
    const idx = messages.findIndex((m) => m.id === msg.id);
    let question = 'Employee requested HR review';
    for (let i = idx - 1; i >= 0; i -= 1) {
      if (messages[i].role === 'user' && messages[i].text) {
        question = messages[i].text;
        break;
      }
    }
    try {
      const res = await escalateToHR(
        {
          conversation_id: threadId,
          question,
          policy_summary: msg.answer || '',
        },
        token
      );
      setPendingHitl({
        id: res.request_id,
        status: res.status,
        created_at: res.created_at,
      });
      showToast('Escalated to HR for approval');
    } catch (err) {
      showToast('Failed to escalate: ' + err.message);
    }
  };

  const mobileDrawerOpen = (showLeft || showRight) && window.innerWidth <= 1024;
  const needsAuth = !demoMode && !user;

  return (
    <div className="app-shell">
      <Header
        demoMode={demoMode}
        onToggleMode={() => {
          setDemoMode((v) => !v);
          showToast('Switched to ' + (demoMode ? 'Live FastAPI' : 'Demo Mode'));
        }}
        user={user}
        onLogout={handleLogout}
        threadId={threadId}
        onCopyThread={() => copyText(threadId, 'Copied ' + threadId)}
        onNewChat={handleNewChat}
        onToggleLeft={() => setShowLeft((v) => !v)}
        onToggleRight={() => setShowRight((v) => !v)}
      />

      {needsAuth ? (
        <main className="chat-main" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 24 }}>
          <form
            onSubmit={handleAuthSubmit}
            className="file-card"
            style={{ width: '100%', maxWidth: 380, padding: 24, display: 'flex', flexDirection: 'column', gap: 12 }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <Lock size={18} />
              <h2 className="section-title" style={{ fontSize: 16 }}>
                {authMode === 'login' ? 'Sign in to OpsAssist AI' : 'Create OpsAssist AI Account'}
              </h2>
            </div>
            <p className="helper-mono">
              Conversations are persisted in Neon PostgreSQL per authenticated user.
            </p>
            <input
              type="email"
              required
              placeholder="you@company.com"
              value={authEmail}
              onChange={(e) => setAuthEmail(e.target.value)}
              className="num-input"
              style={{ width: '100%', textAlign: 'left', padding: '8px 10px' }}
            />
            <input
              type="password"
              required
              minLength={6}
              placeholder="Password (min 6 chars)"
              value={authPassword}
              onChange={(e) => setAuthPassword(e.target.value)}
              className="num-input"
              style={{ width: '100%', textAlign: 'left', padding: '8px 10px' }}
            />
            {authError && (
              <p style={{ color: '#ef4444', fontSize: 12, margin: 0 }}>{authError}</p>
            )}
            <button type="submit" disabled={authLoading} className="btn-upload ready" style={{ marginTop: 4 }}>
              {authLoading ? 'Please wait...' : authMode === 'login' ? 'Sign In' : 'Create Account'}
            </button>
            <button
              type="button"
              onClick={() => {
                setAuthMode((m) => (m === 'login' ? 'register' : 'login'));
                setAuthError('');
              }}
              style={{ background: 'none', border: 'none', color: '#2563eb', cursor: 'pointer', fontSize: 12 }}
            >
              {authMode === 'login' ? 'Need an account? Register' : 'Already have an account? Sign in'}
            </button>
          </form>
        </main>
      ) : (
        <div className="workspace">
          {mobileDrawerOpen && (
            <div
              className="drawer-backdrop"
              onClick={() => {
                setShowLeft(false);
                setShowRight(false);
              }}
            />
          )}

          {showLeft && (
            <Sidebar
              conversations={conversations}
              activeConversationId={threadId}
              onSelectConversation={handleSelectConversation}
              onNewChat={handleNewChat}
              files={files}
              pineconeTopK={pineconeTopK}
              setPineconeTopK={setPineconeTopK}
              useWebSearch={useWebSearch}
              setUseWebSearch={setUseWebSearch}
              tavilyMaxResults={tavilyMaxResults}
              setTavilyMaxResults={setTavilyMaxResults}
              onOpenPayload={() => setShowPayload(true)}
            />
          )}

          <ChatArea
            messages={messages}
            query={query}
            setQuery={setQuery}
            loading={loading}
            pendingHitl={pendingHitl}
            pineconeTopK={pineconeTopK}
            useWebSearch={useWebSearch}
            tavilyMaxResults={tavilyMaxResults}
            onSend={handleSend}
            onEscalateToHR={handleEscalateToHR}
            onInspectTrace={(msg) => {
              setWorkflowSteps(msg.trace);
              setCitations(msg.citations);
              setWorkflowDone(true);
              setRightTab('workflow');
              setShowRight(true);
            }}
          />

          {showRight && (
            <RightPanel
              rightTab={rightTab}
              setRightTab={setRightTab}
              citeFilter={citeFilter}
              setCiteFilter={setCiteFilter}
              workflowSteps={workflowSteps}
              workflowDone={workflowDone}
              citations={citations}
            />
          )}
        </div>
      )}

      {showPayload && (
        <PayloadModal
          payload={chatPayload}
          onCopy={(text) => copyText(text, 'Payload copied')}
          onClose={() => setShowPayload(false)}
        />
      )}

      {toast && (
        <div className="toast">
          <CheckCircle2 size={14} color="#34d399" />
          <span>{toast}</span>
        </div>
      )}
    </div>
  );
}
