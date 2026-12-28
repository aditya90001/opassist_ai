import React from 'react';
import { Braces, MessageSquare, MessageSquarePlus, ShieldCheck } from 'lucide-react';
import { INDEX_NAME } from '../config';

export default function Sidebar({
  conversations,
  activeConversationId,
  onSelectConversation,
  onNewChat,
  files,
  pineconeTopK,
  setPineconeTopK,
  useWebSearch,
  setUseWebSearch,
  tavilyMaxResults,
  setTavilyMaxResults,
  onOpenPayload,
}) {
  return (
    <aside className="sidebar">
      <div className="sidebar-scroll">
        {/* Persistent Conversation History */}
        <section className="sidebar-section">
          <div className="section-header">
            <div className="section-title-group">
              <MessageSquare size={14} />
              <h2 className="section-title">Conversations</h2>
            </div>
            <button
              type="button"
              className="kb-badge"
              onClick={onNewChat}
              title="Start new conversation"
              style={{ cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: 4 }}
            >
              <MessageSquarePlus size={12} />
              <span>New</span>
            </button>
          </div>

          <div className="file-list">
            {conversations.length === 0 ? (
              <p className="file-empty">No previous conversations yet.</p>
            ) : (
              conversations.map((conv) => {
                const isActive = conv.id === activeConversationId;
                return (
                  <button
                    key={conv.id}
                    type="button"
                    className="file-card"
                    onClick={() => onSelectConversation(conv.id)}
                    style={{
                      width: '100%',
                      textAlign: 'left',
                      cursor: 'pointer',
                      borderColor: isActive ? '#2563eb' : undefined,
                      background: isActive ? 'rgba(37, 99, 235, 0.08)' : undefined,
                    }}
                  >
                    <div className="file-card-main">
                      <div className="file-card-top">
                        <span className="file-name" title={conv.title}>{conv.title || 'New Conversation'}</span>
                      </div>
                      <div className="file-meta">
                        <span>{conv.id.slice(0, 8)}</span>
                        <span>·</span>
                        <span>{isActive ? 'Active' : 'Resume'}</span>
                      </div>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </section>

        {/* Company-Approved Knowledge Base (Read-Only) */}
        <section className="sidebar-section">
          <div className="section-header">
            <div className="section-title-group">
              <ShieldCheck size={14} />
              <h2 className="section-title">Company Knowledge Base</h2>
            </div>
            <span className="kb-badge">Admin Managed</span>
          </div>

          <p className="helper-mono" style={{ marginBottom: 8 }}>
            Answers are grounded strictly in company-approved IT, HR, and security policies.
          </p>

          <div className="file-list">
            {files.length === 0 ? (
              <p className="file-empty">No approved documents listed.</p>
            ) : (
              files.map((file) => {
                const badgeCls =
                  file.type === 'PDF'
                    ? 'file-type-badge pdf'
                    : file.type === 'DOCX'
                    ? 'file-type-badge docx'
                    : 'file-type-badge txt';
                return (
                  <div key={file.id} className="file-card">
                    <div className="file-card-main">
                      <div className="file-card-top">
                        <span className={badgeCls}>{file.type}</span>
                        <span className="file-name" title={file.name}>{file.name}</span>
                      </div>
                      <div className="file-meta">
                        <span>{file.size}</span>
                        <span>·</span>
                        <span>{file.chunks !== null ? file.chunks + ' chunks' : 'approved'}</span>
                        <span>·</span>
                        <span className="status-indexed">Approved</span>
                      </div>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </section>

        {/* Pinecone Retrieval */}
        <section className="sidebar-section">
          <div className="section-header">
            <div className="section-title-group">
              <span className="dot teal" />
              <h2 className="section-title">Pinecone Retrieval</h2>
            </div>
            <span className="kb-badge">Vector KB</span>
          </div>

          <div>
            <div className="control-row">
              <label className="control-label">
                Top-K <span className="control-sub">(top_k)</span>
              </label>
              <input
                type="number"
                min={1}
                max={10}
                value={pineconeTopK}
                onChange={(e) => setPineconeTopK(Math.max(1, Math.min(10, Number(e.target.value) || 1)))}
                className="num-input"
              />
            </div>
            <input
              type="range"
              min={1}
              max={10}
              value={pineconeTopK}
              onChange={(e) => setPineconeTopK(Number(e.target.value))}
              className="range-input"
            />
          </div>

          <p className="helper-mono">Index: {INDEX_NAME} · managed on server</p>
        </section>

        {/* Tavily Web Search */}
        <section className="sidebar-section">
          <div className="section-header">
            <div className="section-title-group">
              <span className="dot sky" />
              <h2 className="section-title">Web Search (Tavily)</h2>
            </div>
            <label className="switch" title="Toggle use_web_search">
              <input
                type="checkbox"
                checked={useWebSearch}
                onChange={(e) => setUseWebSearch(e.target.checked)}
              />
              <span className="switch-slider" />
            </label>
          </div>

          <div className={!useWebSearch ? 'disabled-block' : ''}>
            <div className="control-row">
              <label className="control-label">
                Max Results <span className="control-sub">(tavily_max_results)</span>
              </label>
              <input
                type="number"
                min={1}
                max={10}
                disabled={!useWebSearch}
                value={tavilyMaxResults}
                onChange={(e) => setTavilyMaxResults(Math.max(1, Math.min(10, Number(e.target.value) || 1)))}
                className="num-input"
              />
            </div>
            <p className="helper-mono">Maps directly to use_web_search</p>
          </div>
        </section>
      </div>

      <div className="sidebar-footer">
        <button type="button" className="btn-payload" onClick={onOpenPayload}>
          <Braces size={14} />
          <span>Preview /api/chat Payload</span>
        </button>
      </div>
    </aside>
  );
}
