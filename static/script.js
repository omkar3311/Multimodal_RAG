document.addEventListener("DOMContentLoaded", () => {
    const STORAGE_KEY = "omnirag_independent_sessions_v2";

    const sidebar = document.getElementById("sidebar");
    const sidebarOverlay = document.getElementById("sidebarOverlay");
    const openSidebarBtn = document.getElementById("openSidebarBtn");
    const closeSidebarBtn = document.getElementById("closeSidebarBtn");
    const newChatBtn = document.getElementById("newChatBtn");
    const chatSessionsList = document.getElementById("chatSessionsList");
    const clearAllSessionsBtn = document.getElementById("clearAllSessionsBtn");

    const sidebarFilesList = document.getElementById("sidebarFilesList");
    const filesCountBadge = document.getElementById("filesCountBadge");
    const topbarFilesBadge = document.getElementById("topbarFilesBadge");
    const activeFilesLabel = document.getElementById("activeFilesLabel");
    const activeChatTitle = document.getElementById("activeChatTitle");

    const chatContainer = document.getElementById("chatContainer");
    const heroWelcome = document.getElementById("heroWelcome");
    const typingIndicator = document.getElementById("typingIndicator");

    const queryInput = document.getElementById("queryInput");
    const sendBtn = document.getElementById("sendBtn");
    const attachBtn = document.getElementById("attachBtn");
    const topbarUploadBtn = document.getElementById("topbarUploadBtn");
    const multimodalInput = document.getElementById("multimodalInput");
    const clearChatBtn = document.getElementById("clearChatBtn");

    const uploadModal = document.getElementById("uploadModal");
    const uploadProgressBar = document.getElementById("uploadProgressBar");
    const progressPercentage = document.getElementById("progressPercentage");
    const progressCurrentStatus = document.getElementById("progressCurrentStatus");
    const modalFilesList = document.getElementById("modalFilesList");
    const dragDropOverlay = document.getElementById("dragDropOverlay");
    const toast = document.getElementById("toast");

    let sessions = [];
    let currentSessionId = null;
    let progressTimer = null;

    function init() {
        loadStoredData();
        setupEventListeners();

        if (sessions.length === 0) {
            createNewSession();
        } else {
            switchSession(sessions[0].id);
        }
    }

    function loadStoredData() {
        try {
            const stored = localStorage.getItem(STORAGE_KEY);
            sessions = stored ? JSON.parse(stored) : [];
        } catch {
            sessions = [];
        }
    }

    function saveSessions() {
        try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
        } catch (e) {
            console.warn("Storage quota exceeded", e);
        }
    }

    function showToast(message, type = "info") {
        toast.className = `toast-notification ${type} show`;
        let iconHtml = '<i class="fa-solid fa-circle-info"></i>';
        if (type === "success") iconHtml = '<i class="fa-solid fa-circle-check"></i>';
        if (type === "error") iconHtml = '<i class="fa-solid fa-circle-exclamation"></i>';

        toast.innerHTML = `${iconHtml}<span>${escapeHtml(message)}</span>`;

        setTimeout(() => {
            toast.classList.remove("show");
        }, 3400);
    }

    function escapeHtml(text) {
        if (!text) return "";
        return text
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#039;");
    }

    function getFileModality(filename) {
        const ext = filename.split(".").pop().toLowerCase();
        if (ext === "pdf") return { type: "pdf", icon: "fa-regular fa-file-pdf", label: "PDF" };
        if (ext === "csv") return { type: "csv", icon: "fa-solid fa-table", label: "CSV" };
        if (["txt", "md", "text"].includes(ext)) return { type: "text", icon: "fa-regular fa-file-lines", label: "TXT" };
        if (["mp3", "wav", "m4a", "ogg", "flac", "aac", "wma"].includes(ext)) {
            return { type: "audio", icon: "fa-solid fa-microphone", label: "AUDIO" };
        }
        if (["mp4", "mkv", "avi", "mov", "webm", "flv", "wmv"].includes(ext)) {
            return { type: "video", icon: "fa-solid fa-video", label: "VIDEO" };
        }
        return { type: "doc", icon: "fa-regular fa-file", label: ext.toUpperCase() };
    }

    function getCurrentSession() {
        return sessions.find(s => s.id === currentSessionId);
    }

    function renderSessionFiles(session) {
        const files = session && session.files ? session.files : [];
        filesCountBadge.textContent = files.length;

        if (files.length === 0) {
            sidebarFilesList.innerHTML = `
                <div class="empty-files-state">
                    <i class="fa-solid fa-folder-open"></i>
                    <span>No files in this chat</span>
                </div>
            `;
            activeFilesLabel.textContent = "No files attached";
            topbarFilesBadge.style.opacity = "0.7";
            return;
        }

        topbarFilesBadge.style.opacity = "1";
        if (files.length === 1) {
            activeFilesLabel.textContent = files[0];
        } else if (files.length <= 2) {
            activeFilesLabel.textContent = files.join(", ");
        } else {
            activeFilesLabel.textContent = `${files.length} files attached`;
        }

        sidebarFilesList.innerHTML = "";
        files.forEach(file => {
            const mod = getFileModality(file);
            const item = document.createElement("div");
            item.className = "file-preview-item";
            item.innerHTML = `
                <div class="file-preview-left">
                    <i class="${mod.icon}"></i>
                    <span class="file-preview-name" title="${escapeHtml(file)}">${escapeHtml(file)}</span>
                </div>
                <span class="file-mod-pill ${mod.type}">${mod.label}</span>
            `;
            sidebarFilesList.appendChild(item);
        });
    }

    function createNewSession() {
        const currentSession = getCurrentSession();
        if (currentSession && currentSession.messages.length === 0 && (!currentSession.files || currentSession.files.length === 0)) {
            switchSession(currentSession.id);
            return;
        }

        const newId = "chat_" + Date.now();
        const newSession = {
            id: newId,
            title: "New Chat",
            createdAt: Date.now(),
            messages: [],
            files: []
        };

        sessions.unshift(newSession);
        saveSessions();
        renderSidebarSessions();
        switchSession(newId);
        queryInput.focus();
    }

    function switchSession(sessionId) {
        currentSessionId = sessionId;
        const session = getCurrentSession();
        if (!session) return;

        activeChatTitle.textContent = session.title || "New Chat";
        renderSidebarSessions();
        renderSessionFiles(session);
        renderSessionMessages(session);

        if (window.innerWidth <= 900) {
            sidebar.classList.remove("open");
            sidebarOverlay.classList.remove("show");
        }
    }

    function deleteSession(sessionId, event) {
        if (event) event.stopPropagation();
        sessions = sessions.filter(s => s.id !== sessionId);
        saveSessions();

        if (sessions.length === 0) {
            createNewSession();
        } else if (currentSessionId === sessionId) {
            switchSession(sessions[0].id);
        } else {
            renderSidebarSessions();
        }
        showToast("Chat removed", "info");
    }

    function clearAllSessions() {
        if (!confirm("Are you sure you want to clear all chat conversations?")) return;
        sessions = [];
        saveSessions();
        createNewSession();
        showToast("All conversations cleared", "info");
    }

    function renderSidebarSessions() {
        chatSessionsList.innerHTML = "";

        sessions.forEach(session => {
            const item = document.createElement("div");
            item.className = `session-item ${session.id === currentSessionId ? "active" : ""}`;
            item.onclick = () => switchSession(session.id);

            const fileCount = session.files ? session.files.length : 0;
            const fileBadgeHtml = fileCount > 0 ? `<span class="badge-count" style="font-size:9.5px; padding:0 5px;" title="${fileCount} file(s)">${fileCount}</span>` : "";

            item.innerHTML = `
                <div class="session-item-content">
                    <i class="fa-regular fa-message"></i>
                    <span class="session-title-text">${escapeHtml(session.title)}</span>
                    ${fileBadgeHtml}
                </div>
                <button class="session-delete-btn" title="Delete conversation">
                    <i class="fa-regular fa-trash-can"></i>
                </button>
            `;

            const delBtn = item.querySelector(".session-delete-btn");
            delBtn.onclick = (e) => deleteSession(session.id, e);

            chatSessionsList.appendChild(item);
        });
    }

    function renderSessionMessages(session) {
        chatContainer.innerHTML = "";

        if (!session.messages || session.messages.length === 0) {
            chatContainer.appendChild(heroWelcome);
            heroWelcome.hidden = false;
            attachSuggestionListeners();
            return;
        }

        heroWelcome.hidden = true;
        session.messages.forEach(msg => {
            appendMessageToDom(msg.role, msg.content, msg.timestamp, msg.sources, false);
        });

        scrollToBottom();
    }

    function formatTime(timestamp) {
        if (!timestamp) return "";
        const date = new Date(timestamp);
        return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    }

    function appendMessageToDom(role, content, timestamp, sources = null, shouldAnimate = true) {
        if (heroWelcome && !heroWelcome.hidden) {
            heroWelcome.hidden = true;
        }

        const wrapper = document.createElement("div");
        wrapper.className = `message-wrapper ${role}`;
        if (!shouldAnimate) wrapper.style.animation = "none";

        const formattedTime = formatTime(timestamp || Date.now());

        if (role === "user") {
            wrapper.innerHTML = `
                <div class="msg-avatar">
                    <i class="fa-solid fa-user"></i>
                </div>
                <div class="msg-body">
                    <div class="msg-bubble">${escapeHtml(content).replace(/\n/g, "<br>")}</div>
                    <span class="msg-meta">${formattedTime}</span>
                </div>
            `;
        } else {
            let renderedMarkdown = content;
            if (window.marked) {
                try {
                    renderedMarkdown = window.marked.parse(content);
                } catch {
                    renderedMarkdown = escapeHtml(content).replace(/\n/g, "<br>");
                }
            } else {
                renderedMarkdown = escapeHtml(content).replace(/\n/g, "<br>");
            }

            let sourcesHtml = "";
            if (sources && sources.length > 0) {
                const sourceCardsHtml = sources.map(s => {
                    const mod = getFileModality(s.source || "Document");
                    const simScore = s.score ? s.score.toFixed(3) : "—";
                    return `
                        <div class="source-card">
                            <div class="source-card-header">
                                <span class="source-card-title">
                                    <span class="file-mod-pill ${mod.type}">${mod.label}</span>
                                    ${escapeHtml(s.source || "Context Document")}
                                </span>
                                <div class="source-scores">
                                    <span class="score-tag" title="Relevance Score">Score: ${simScore}</span>
                                </div>
                            </div>
                            <div class="source-card-snippet">${escapeHtml(s.content)}</div>
                        </div>
                    `;
                }).join("");

                sourcesHtml = `
                    <div class="sources-accordion">
                        <button class="sources-toggle-btn" type="button">
                            <div class="sources-title-left">
                                <i class="fa-solid fa-file-lines"></i>
                                <span>Referenced ${sources.length} chunk(s) from this chat</span>
                            </div>
                            <i class="fa-solid fa-chevron-down arrow-icon"></i>
                        </button>
                        <div class="sources-drawer">
                            ${sourceCardsHtml}
                        </div>
                    </div>
                `;
            }

            wrapper.innerHTML = `
                <div class="msg-avatar">
                    <i class="fa-solid fa-robot"></i>
                </div>
                <div class="msg-body">
                    <div class="msg-bubble">${renderedMarkdown}</div>
                    ${sourcesHtml}
                    <span class="msg-meta">Assistant · ${formattedTime}</span>
                </div>
            `;

            const accordionBtn = wrapper.querySelector(".sources-toggle-btn");
            if (accordionBtn) {
                accordionBtn.addEventListener("click", () => {
                    const acc = accordionBtn.closest(".sources-accordion");
                    acc.classList.toggle("open");
                });
            }
        }

        chatContainer.appendChild(wrapper);

        if (window.hljs) {
            wrapper.querySelectorAll("pre code").forEach(block => {
                window.hljs.highlightElement(block);
            });
        }

        scrollToBottom();
    }

    function scrollToBottom() {
        chatContainer.scrollTop = chatContainer.scrollHeight;
    }

    function showTyping() {
        typingIndicator.hidden = false;
        scrollToBottom();
    }

    function hideTyping() {
        typingIndicator.hidden = true;
    }

    function attachSuggestionListeners() {
        document.querySelectorAll(".suggestion-card").forEach(card => {
            card.onclick = () => {
                const prompt = card.getAttribute("data-prompt");
                if (prompt) {
                    queryInput.value = prompt;
                    queryInput.style.height = "auto";
                    queryInput.style.height = queryInput.scrollHeight + "px";
                    sendMessage();
                }
            };
        });
    }

    async function sendMessage() {
        const query = queryInput.value.trim();
        if (!query) return;

        const session = getCurrentSession();
        if (!session) return;

        if (session.messages.length === 0) {
            const truncatedTitle = query.length > 26 ? query.substring(0, 26) + "..." : query;
            session.title = truncatedTitle;
            activeChatTitle.textContent = truncatedTitle;
            renderSidebarSessions();
        }

        const now = Date.now();
        const userMsg = {
            role: "user",
            content: query,
            timestamp: now
        };

        session.messages.push(userMsg);
        saveSessions();
        appendMessageToDom("user", query, now, null, true);

        queryInput.value = "";
        queryInput.style.height = "24px";
        sendBtn.disabled = true;

        showTyping();

        const formData = new FormData();
        formData.append("query", query);
        formData.append("session_id", session.id);

        try {
            const response = await fetch("/chat", {
                method: "POST",
                body: formData
            });

            const data = await response.json();
            hideTyping();
            sendBtn.disabled = false;

            if (!data.success) {
                showToast(data.message || "Failed to generate answer.", "error");
                return;
            }

            const assistantSources = (data.reranked_chunks || []).map(c => ({
                content: c.content,
                score: c.score,
                source: data.filename || "Session Document"
            }));

            const assistantMsg = {
                role: "assistant",
                content: data.answer,
                timestamp: Date.now(),
                sources: assistantSources
            };

            session.messages.push(assistantMsg);
            saveSessions();

            appendMessageToDom("assistant", data.answer, assistantMsg.timestamp, assistantSources, true);

        } catch (err) {
            hideTyping();
            sendBtn.disabled = false;
            showToast("Server error during chat query.", "error");
            console.error("Chat error:", err);
        }
    }

    function setStage(stageId, state) {
        const el = document.getElementById(stageId);
        if (!el) return;
        el.classList.remove("active", "done");
        if (state === "active") el.classList.add("active");
        if (state === "done") el.classList.add("done");
    }

    function startUploadAnimation(fileNames) {
        uploadModal.hidden = false;
        uploadProgressBar.style.width = "0%";
        progressPercentage.textContent = "0%";
        progressCurrentStatus.textContent = "Uploading files to chat...";

        modalFilesList.innerHTML = "";
        fileNames.forEach(name => {
            const mod = getFileModality(name);
            const pill = document.createElement("div");
            pill.className = "modal-file-pill";
            pill.innerHTML = `<i class="${mod.icon}"></i><span>${escapeHtml(name)}</span>`;
            modalFilesList.appendChild(pill);
        });

        setStage("stage1", "active");
        setStage("stage2", "");
        setStage("stage3", "");
        setStage("stage4", "");

        let progress = 5;
        uploadProgressBar.style.width = `${progress}%`;
        progressPercentage.textContent = `${progress}%`;

        if (progressTimer) clearInterval(progressTimer);

        progressTimer = setInterval(() => {
            if (progress < 25) {
                progress += 5;
                setStage("stage1", "active");
                progressCurrentStatus.textContent = "Transferring files to server...";
            } else if (progress < 55) {
                setStage("stage1", "done");
                setStage("stage2", "active");
                progress += 3;
                progressCurrentStatus.textContent = "Transcribing audio/video with OpenAI Whisper...";
            } else if (progress < 80) {
                setStage("stage2", "done");
                setStage("stage3", "active");
                progress += 2;
                progressCurrentStatus.textContent = "Splitting documents into passages...";
            } else if (progress < 92) {
                setStage("stage3", "done");
                setStage("stage4", "active");
                progress += 1;
                progressCurrentStatus.textContent = "Updating ChromaDB collection for this chat...";
            }

            uploadProgressBar.style.width = `${progress}%`;
            progressPercentage.textContent = `${progress}%`;
        }, 170);
    }

    function finishUploadAnimation(success, message) {
        if (progressTimer) clearInterval(progressTimer);

        if (success) {
            setStage("stage1", "done");
            setStage("stage2", "done");
            setStage("stage3", "done");
            setStage("stage4", "done");

            uploadProgressBar.style.width = "100%";
            progressPercentage.textContent = "100%";
            progressCurrentStatus.textContent = "Indexing complete!";

            setTimeout(() => {
                uploadModal.hidden = true;
                showToast(message || "Files successfully attached to this chat!", "success");
                queryInput.focus();
            }, 600);
        } else {
            uploadModal.hidden = true;
            showToast(message || "Upload and indexing failed.", "error");
        }
    }

    async function handleFilesUpload(fileList) {
        if (!fileList || fileList.length === 0) return;

        const session = getCurrentSession();
        if (!session) return;

        const filesArray = Array.from(fileList);
        const fileNames = filesArray.map(f => f.name);

        startUploadAnimation(fileNames);

        const formData = new FormData();
        filesArray.forEach(file => {
            formData.append("files", file);
        });
        formData.append("session_id", session.id);

        try {
            const response = await fetch("/upload", {
                method: "POST",
                body: formData
            });

            const data = await response.json();

            if (!data.success) {
                finishUploadAnimation(false, data.message);
                return;
            }

            session.files = data.filenames || [data.filename];
            saveSessions();
            renderSessionFiles(session);
            renderSidebarSessions();

            finishUploadAnimation(true, `${session.files.length} file(s) indexed for this chat!`);

        } catch (err) {
            console.error("Upload error:", err);
            finishUploadAnimation(false, "Network error during upload and transcription.");
        } finally {
            multimodalInput.value = "";
        }
    }

    function setupEventListeners() {
        newChatBtn.addEventListener("click", createNewSession);
        clearAllSessionsBtn.addEventListener("click", clearAllSessions);

        clearChatBtn.addEventListener("click", async () => {
            const session = getCurrentSession();
            if (!session) return;
            if (!confirm("Clear messages in this chat?")) return;

            session.messages = [];
            saveSessions();
            renderSessionMessages(session);

            const formData = new FormData();
            formData.append("session_id", session.id);
            try {
                await fetch("/clear", { method: "POST", body: formData });
            } catch {}
            showToast("Chat messages cleared", "info");
        });

        attachBtn.addEventListener("click", () => multimodalInput.click());
        topbarUploadBtn.addEventListener("click", () => multimodalInput.click());

        multimodalInput.addEventListener("change", () => {
            if (multimodalInput.files && multimodalInput.files.length > 0) {
                handleFilesUpload(multimodalInput.files);
            }
        });

        sendBtn.addEventListener("click", sendMessage);

        queryInput.addEventListener("input", () => {
            queryInput.style.height = "auto";
            queryInput.style.height = Math.min(queryInput.scrollHeight, 160) + "px";
        });

        queryInput.addEventListener("keydown", (e) => {
            if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });

        document.addEventListener("keydown", (e) => {
            if ((e.metaKey || e.ctrlKey) && e.key === "k") {
                e.preventDefault();
                createNewSession();
            }
        });

        window.addEventListener("dragover", (e) => {
            e.preventDefault();
            dragDropOverlay.hidden = false;
        });

        window.addEventListener("dragleave", (e) => {
            if (e.relatedTarget === null) {
                dragDropOverlay.hidden = true;
            }
        });

        window.addEventListener("drop", (e) => {
            e.preventDefault();
            dragDropOverlay.hidden = true;
            if (e.dataTransfer && e.dataTransfer.files.length > 0) {
                handleFilesUpload(e.dataTransfer.files);
            }
        });

        openSidebarBtn.addEventListener("click", () => {
            sidebar.classList.add("open");
            sidebarOverlay.classList.add("show");
        });

        closeSidebarBtn.addEventListener("click", () => {
            sidebar.classList.remove("open");
            sidebarOverlay.classList.remove("show");
        });

        sidebarOverlay.addEventListener("click", () => {
            sidebar.classList.remove("open");
            sidebarOverlay.classList.remove("show");
        });

        attachSuggestionListeners();
    }

    init();
});