
const API_URL = "/applications";

const form = document.getElementById("application-form");
const applicationsBody = document.getElementById("applications-body");
const message = document.getElementById("message");
const submitButton = document.getElementById("submit-button");
const cancelEditButton = document.getElementById("cancel-edit");

const listControls = document.getElementById("list-controls");
const searchInput = document.getElementById("search-input");
const statusFilter = document.getElementById("status-filter");
const sortSelect = document.getElementById("sort-select");
const clearFiltersButton = document.getElementById("clear-filters");
const tableWrap = document.querySelector(".table-wrap");

let applications = [];
let editingId = null;
let latestListRequest = 0;
let searchTimer = null;

const today = new Date();
const localToday = new Date(
    today.getTime() - today.getTimezoneOffset() * 60000
).toISOString().split("T")[0];

document.getElementById("applied_on").value = localToday;

function showMessage(text, type = "success") {
    message.textContent = text;
    message.className = `message ${type}`;
    message.hidden = false;
}

function clearMessage() {
    message.hidden = true;
    message.textContent = "";
}

async function apiRequest(url, options = {}) {
    const response = await fetch(url, options);

    if (!response.ok) {
        let errorMessage = `Request failed (${response.status})`;

        try {
            const errorData = await response.json();

            if (Array.isArray(errorData.detail)) {
                errorMessage = errorData.detail
                    .map(error => error.msg)
                    .join(", ");
            } else if (typeof errorData.detail === "string") {
                errorMessage = errorData.detail;
            }
        } catch {
            // Keep the fallback error message.
        }

        throw new Error(errorMessage);
    }

    if (response.status === 204) {
        return null;
    }

    return response.json();
}

function hasActiveFilters() {
    return searchInput.value.trim() !== "" || statusFilter.value !== "";
}

function buildListUrl() {
    const params = new URLSearchParams();
    const query = searchInput.value.trim();

    if (query) {
        params.set("q", query);
    }

    if (statusFilter.value) {
        params.set("status", statusFilter.value);
    }

    params.set("sort", sortSelect.value);

    return `${API_URL}?${params}`;
}

async function loadApplications() {
    // Only the newest request may update the page, so a slow earlier
    // response can never overwrite the results of a later search.
    const requestId = ++latestListRequest;

    tableWrap.classList.add("is-loading");
    clearFiltersButton.hidden = !hasActiveFilters();

    // The summary cards use their own request and ignore failures, so a
    // problem there never hides the list.
    loadStatistics().catch(() => {});

    try {
        const loaded = await apiRequest(buildListUrl());

        if (requestId !== latestListRequest) {
            return;
        }

        applications = loaded;
        renderApplications();
    } catch (error) {
        if (requestId !== latestListRequest) {
            return;
        }

        applicationsBody.innerHTML = `
            <tr>
                <td colspan="5" class="empty-state">
                    Could not load applications. Check that the API is running.
                </td>
            </tr>
        `;
        showMessage(error.message, "error");
    } finally {
        if (requestId === latestListRequest) {
            tableWrap.classList.remove("is-loading");
        }
    }
}

function renderApplications() {
    applicationsBody.replaceChildren();

    if (applications.length === 0) {
        const row = document.createElement("tr");
        const cell = document.createElement("td");

        cell.colSpan = 5;
        cell.className = "empty-state";
        cell.textContent = hasActiveFilters()
            ? "No applications match your search or filter."
            : "No applications yet. Add your first application above.";

        row.appendChild(cell);
        applicationsBody.appendChild(row);
    }

    applications.forEach(application => {
        const row = document.createElement("tr");

        const companyCell = document.createElement("td");
        const companyName = document.createElement("span");
        const roleName = document.createElement("span");

        companyName.className = "company-name";
        companyName.textContent = application.company;

        roleName.className = "role-name";
        roleName.textContent = application.role;

        if (application.job_url) {
            const jobLink = document.createElement("a");
            jobLink.href = application.job_url;
            jobLink.target = "_blank";
            jobLink.rel = "noopener noreferrer";
            jobLink.textContent = "View job posting";
            jobLink.className = "role-name";
            companyCell.append(companyName, roleName, jobLink);
        } else {
            companyCell.append(companyName, roleName);
        }

        const dateCell = document.createElement("td");
        dateCell.textContent = application.applied_on;

        const statusCell = document.createElement("td");
        const badge = document.createElement("span");
        badge.className = `status-badge status-${application.status.toLowerCase()}`;
        badge.textContent = application.status;
        statusCell.appendChild(badge);

        const notesCell = document.createElement("td");
        notesCell.textContent = application.notes || "—";
        notesCell.style.maxWidth = "180px";

        const actionsCell = document.createElement("td");
        const actionGroup = document.createElement("div");
        actionGroup.className = "action-group";

        const editButton = document.createElement("button");
        editButton.type = "button";
        editButton.className = "edit-button";
        editButton.textContent = "Edit";
        editButton.addEventListener("click", () => editApplication(application.id));

        const deleteButton = document.createElement("button");
        deleteButton.type = "button";
        deleteButton.className = "delete-button";
        deleteButton.textContent = "Delete";
        deleteButton.addEventListener("click", () => deleteApplication(application.id));

        actionGroup.append(editButton, deleteButton);
        actionsCell.appendChild(actionGroup);

        row.append(
            companyCell,
            dateCell,
            statusCell,
            notesCell,
            actionsCell
        );

        applicationsBody.appendChild(row);
    });

    const noun = applications.length === 1 ? "application" : "applications";

    document.getElementById("result-count").textContent = hasActiveFilters()
        ? `${applications.length} matching ${noun}`
        : `${applications.length} ${noun}`;
}

// The summary cards always show totals for ALL applications, so they come
// from the stats endpoint and do not change when the list is filtered.
async function loadStatistics() {
    const stats = await apiRequest(`${API_URL}/stats`);

    document.getElementById("total-count").textContent = stats.total;
    document.getElementById("interview-count").textContent =
        stats.by_status.Interview;
    document.getElementById("offer-count").textContent = stats.by_status.Offer;
    document.getElementById("rejected-count").textContent =
        stats.by_status.Rejected;
}

form.addEventListener("submit", async event => {
    event.preventDefault();
    clearMessage();

    const applicationData = {
        company: document.getElementById("company").value.trim(),
        role: document.getElementById("role").value.trim(),
        job_url: document.getElementById("job_url").value.trim() || null,
        status: document.getElementById("status").value,
        applied_on: document.getElementById("applied_on").value,
        notes: document.getElementById("notes").value.trim() || null
    };

    if (!applicationData.company || !applicationData.role) {
        showMessage("Please enter both company name and job role.", "error");
        return;
    }

    if (!applicationData.applied_on) {
        showMessage("Please select the application date.", "error");
        return;
    }

    submitButton.disabled = true;
    submitButton.textContent = editingId === null ? "Saving..." : "Updating...";

    try {
        if (editingId === null) {
            await apiRequest(API_URL, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(applicationData)
            });

            showMessage("Application added successfully.");
        } else {
            await apiRequest(`${API_URL}/${editingId}`, {
                method: "PUT",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(applicationData)
            });

            showMessage("Application updated successfully.");
        }

        resetForm();
        await loadApplications();
    } catch (error) {
        showMessage(error.message, "error");
    } finally {
        submitButton.disabled = false;
        submitButton.textContent = editingId === null
            ? "Save application"
            : "Update application";
    }
});

function editApplication(id) {
    const application = applications.find(item => item.id === id);

    if (!application) {
        showMessage("Application not found.", "error");
        return;
    }

    editingId = id;

    document.getElementById("company").value = application.company;
    document.getElementById("role").value = application.role;
    document.getElementById("job_url").value = application.job_url || "";
    document.getElementById("status").value = application.status;
    document.getElementById("applied_on").value = application.applied_on;
    document.getElementById("notes").value = application.notes || "";

    document.getElementById("form-heading").textContent = "Edit application";
    submitButton.textContent = "Update application";
    cancelEditButton.hidden = false;

    clearMessage();
    document.getElementById("add-application").scrollIntoView({
        behavior: "smooth"
    });
}

async function deleteApplication(id) {
    const application = applications.find(item => item.id === id);

    if (!application) {
        showMessage("Application not found.", "error");
        return;
    }

    const confirmed = window.confirm(
        `Delete the application for ${application.company}? This cannot be undone.`
    );

    if (!confirmed) {
        return;
    }

    clearMessage();

    try {
        await apiRequest(`${API_URL}/${id}`, { method: "DELETE" });

        if (editingId === id) {
            resetForm();
        }

        showMessage("Application deleted successfully.");
        await loadApplications();
    } catch (error) {
        showMessage(error.message, "error");
    }
}

function resetForm() {
    form.reset();
    editingId = null;

    document.getElementById("form-heading").textContent =
        "Add a new application";

    submitButton.textContent = "Save application";
    cancelEditButton.hidden = true;
    document.getElementById("applied_on").value = localToday;
}

cancelEditButton.addEventListener("click", () => {
    resetForm();
    clearMessage();
});

document.getElementById("refresh-button").addEventListener("click", () => {
    clearMessage();
    loadApplications();
});

// Wait until typing pauses before asking the server, so each keystroke
// does not trigger its own request.
searchInput.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(loadApplications, 300);
});

statusFilter.addEventListener("change", loadApplications);
sortSelect.addEventListener("change", loadApplications);

// Pressing Enter in the search box searches immediately instead of
// submitting the page.
listControls.addEventListener("submit", event => {
    event.preventDefault();
    clearTimeout(searchTimer);
    loadApplications();
});

clearFiltersButton.addEventListener("click", () => {
    clearTimeout(searchTimer);
    searchInput.value = "";
    statusFilter.value = "";
    loadApplications();
    searchInput.focus();
});

loadApplications();


/* ---------- AI assistant ---------- */

const aiJobText = document.getElementById("ai-job-text");
const aiJobResult = document.getElementById("ai-job-result");
const aiExtractButton = document.getElementById("ai-extract-button");
const aiEmailText = document.getElementById("ai-email-text");
const aiEmailResult = document.getElementById("ai-email-result");
const aiEmailButton = document.getElementById("ai-email-button");
const aiApplyButton = document.getElementById("ai-apply-button");

let lastEmailSuggestion = null;

function showAiResult(element, lines, isError = false) {
    element.replaceChildren();
    element.className = isError ? "ai-result error" : "ai-result";

    lines.forEach(line => {
        const paragraph = document.createElement("p");
        paragraph.textContent = line;
        element.appendChild(paragraph);
    });

    element.hidden = false;
}

async function callAi(path, text) {
    return apiRequest(`/ai/${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
    });
}

aiExtractButton.addEventListener("click", async () => {
    const text = aiJobText.value.trim();

    if (text.length < 20) {
        showAiResult(aiJobResult, ["Paste a longer job description first."], true);
        return;
    }

    aiExtractButton.disabled = true;
    aiExtractButton.textContent = "Reading...";

    try {
        const { result } = await callAi("extract-job", text);
        const filled = [];

        if (result.company) {
            document.getElementById("company").value = result.company;
            filled.push("company");
        }

        if (result.role) {
            document.getElementById("role").value = result.role;
            filled.push("role");
        }

        if (result.job_url) {
            document.getElementById("job_url").value = result.job_url;
            filled.push("job link");
        }

        const noteParts = [];

        if (result.location) {
            noteParts.push(`Location: ${result.location}`);
        }

        if (result.experience_level) {
            noteParts.push(`Level: ${result.experience_level}`);
        }

        if (result.skills.length > 0) {
            noteParts.push(`Skills: ${result.skills.join(", ")}`);
        }

        if (noteParts.length > 0) {
            document.getElementById("notes").value = noteParts.join("\n");
            filled.push("notes");
        }

        if (filled.length === 0) {
            showAiResult(aiJobResult, [
                "Could not find any details. Try pasting more of the posting."
            ], true);
        } else {
            showAiResult(aiJobResult, [
                `Filled: ${filled.join(", ")}.`,
                "Please check the form below and press Save."
            ]);
            document.getElementById("add-application").scrollIntoView({
                behavior: "smooth"
            });
        }
    } catch (error) {
        showAiResult(aiJobResult, [error.message], true);
    } finally {
        aiExtractButton.disabled = false;
        aiExtractButton.textContent = "Auto-fill the form";
    }
});

aiEmailButton.addEventListener("click", async () => {
    const text = aiEmailText.value.trim();

    aiApplyButton.hidden = true;
    lastEmailSuggestion = null;

    if (text.length < 20) {
        showAiResult(aiEmailResult, ["Paste a longer email first."], true);
        return;
    }

    aiEmailButton.disabled = true;
    aiEmailButton.textContent = "Reading...";

    try {
        const { result } = await callAi("parse-email", text);
        const lines = [];

        if (result.suggested_status) {
            lines.push(
                `Suggested status: ${result.suggested_status} ` +
                `(${result.confidence} confidence)`
            );
            lastEmailSuggestion = result;
            aiApplyButton.hidden = false;
        } else {
            lines.push("Could not tell what this email means. No status suggested.");
        }

        if (result.reasons.length > 0) {
            lines.push(`Because it mentions: ${result.reasons.join(", ")}`);
        }

        if (result.dates.length > 0) {
            lines.push(`Dates found: ${result.dates.join(", ")}`);
        }

        showAiResult(aiEmailResult, lines);
    } catch (error) {
        showAiResult(aiEmailResult, [error.message], true);
    } finally {
        aiEmailButton.disabled = false;
        aiEmailButton.textContent = "Suggest a status";
    }
});

aiApplyButton.addEventListener("click", () => {
    if (!lastEmailSuggestion) {
        return;
    }

    document.getElementById("status").value = lastEmailSuggestion.suggested_status;

    if (lastEmailSuggestion.dates.length > 0) {
        const notes = document.getElementById("notes");
        const line = `Dates from email: ${lastEmailSuggestion.dates.join(", ")}`;
        notes.value = notes.value ? `${notes.value}\n${line}` : line;
    }

    showAiResult(aiEmailResult, [
        editingId === null
            ? "Applied to the form below. To update an existing application, " +
              "click Edit on it first, then use this button."
            : "Applied to the form below. Press Update to save."
    ]);

    document.getElementById("add-application").scrollIntoView({
        behavior: "smooth"
    });
});


/* ---------- AI assistant: resume match and message drafts ---------- */

const aiMatchResume = document.getElementById("ai-match-resume");
const aiMatchJob = document.getElementById("ai-match-job");
const aiMatchButton = document.getElementById("ai-match-button");
const aiMatchResult = document.getElementById("ai-match-result");

const aiDraftButton = document.getElementById("ai-draft-button");
const aiDraftResult = document.getElementById("ai-draft-result");
const aiDraftEditor = document.getElementById("ai-draft-editor");
const aiDraftBody = document.getElementById("ai-draft-body");
const aiDraftCopy = document.getElementById("ai-draft-copy");

async function postAi(path, body) {
    return apiRequest(`/ai/${path}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
    });
}

aiMatchButton.addEventListener("click", async () => {
    const resumeText = aiMatchResume.value.trim();
    const jobText = aiMatchJob.value.trim();

    if (resumeText.length < 20 || jobText.length < 20) {
        showAiResult(aiMatchResult, [
            "Paste both your resume and the job description first."
        ], true);
        return;
    }

    aiMatchButton.disabled = true;
    aiMatchButton.textContent = "Checking...";

    try {
        const { result } = await postAi("match-resume", {
            resume_text: resumeText,
            job_text: jobText
        });

        const lines = [`Match: ${result.match_percent}%`];

        if (result.matched_skills.length > 0) {
            lines.push(`You have: ${result.matched_skills.join(", ")}`);
        }

        if (result.missing_skills.length > 0) {
            lines.push(`Missing: ${result.missing_skills.join(", ")}`);
        }

        result.suggestions.forEach(suggestion => lines.push(`• ${suggestion}`));

        if (result.note) {
            lines.push(result.note);
        }

        showAiResult(aiMatchResult, lines);
    } catch (error) {
        showAiResult(aiMatchResult, [error.message], true);
    } finally {
        aiMatchButton.disabled = false;
        aiMatchButton.textContent = "Check match";
    }
});

aiDraftButton.addEventListener("click", async () => {
    const company = document.getElementById("ai-draft-company").value.trim()
        || document.getElementById("company").value.trim();
    const role = document.getElementById("ai-draft-role").value.trim()
        || document.getElementById("role").value.trim();

    aiDraftEditor.hidden = true;

    if (!company || !role) {
        showAiResult(aiDraftResult, [
            "Enter a company and a role here, or fill them in the form below."
        ], true);
        return;
    }

    const body = {
        kind: document.getElementById("ai-draft-kind").value,
        tone: document.getElementById("ai-draft-tone").value,
        company,
        role
    };

    const name = document.getElementById("ai-draft-name").value.trim();

    if (name) {
        body.candidate_name = name;
    }

    if (document.getElementById("ai-draft-use-skills").checked) {
        const resumeText = aiMatchResume.value.trim();
        const jobText = aiMatchJob.value.trim();

        if (resumeText.length < 20 || jobText.length < 20) {
            showAiResult(aiDraftResult, [
                "To mention matching skills, paste your resume and the job " +
                "description in the match box first."
            ], true);
            return;
        }

        body.resume_text = resumeText;
        body.job_text = jobText;
    }

    aiDraftButton.disabled = true;
    aiDraftButton.textContent = "Writing...";

    try {
        const { result } = await postAi("draft", body);

        showAiResult(aiDraftResult, [
            result.subject ? `Subject: ${result.subject}` : "No subject line needed.",
            "Review and edit the text below before you use it."
        ]);

        aiDraftBody.value = result.body;
        aiDraftEditor.hidden = false;
    } catch (error) {
        showAiResult(aiDraftResult, [error.message], true);
    } finally {
        aiDraftButton.disabled = false;
        aiDraftButton.textContent = "Write draft";
    }
});

aiDraftCopy.addEventListener("click", async () => {
    try {
        await navigator.clipboard.writeText(aiDraftBody.value);
        aiDraftCopy.textContent = "Copied";
    } catch {
        // Clipboard access can be blocked, so fall back to manual copy.
        aiDraftBody.select();
        aiDraftCopy.textContent = "Press Ctrl+C to copy";
    }

    setTimeout(() => {
        aiDraftCopy.textContent = "Copy to clipboard";
    }, 2000);
});


/* ---------- AI assistant panel: collapsed until opened ---------- */

const aiPanel = document.getElementById("ai-assistant");

function openAiPanelWhenLinked() {
    if (window.location.hash === "#ai-assistant") {
        aiPanel.open = true;
    }
}

document.querySelector('a[href="#ai-assistant"]').addEventListener("click", () => {
    aiPanel.open = true;
});

window.addEventListener("hashchange", openAiPanelWhenLinked);
openAiPanelWhenLinked();

/* Say which engine is really in use (rule-based or a language model). */
async function showAiEngine() {
    try {
        const status = await apiRequest("/ai/status");
        const note = document.getElementById("ai-engine-note");

        const usesModel = status.engine === "language model" && status.model;

        note.textContent = usesModel
            ? `the language model ${status.model}`
            : "a built-in rule-based engine";
        document.getElementById("chat-engine").textContent = usesModel
            ? `Language model: ${status.model}`
            : "Rule-based engine";
    } catch (error) {
        /* Keep the default wording if the status cannot be read. */
    }
}

showAiEngine();


/* ---------- Chat assistant (floating button) ---------- */

const chatLauncher = document.getElementById("chat-launcher");
const chatWindow = document.getElementById("chat-window");
const chatClose = document.getElementById("chat-close");
const chatMessages = document.getElementById("chat-messages");
const chatSuggestions = document.getElementById("chat-suggestions");
const chatForm = document.getElementById("chat-form");
const chatInput = document.getElementById("chat-input");
const chatSend = document.getElementById("chat-send");

const CHAT_HISTORY_TURNS = 6;
const CHAT_WELCOME = "Hi! I'm the CareerTrack assistant. Ask me about your "
    + "applications or how to use the tracker.";
const CHAT_STARTERS = [
    "How many applications do I have?",
    "Which ones need a follow-up?",
    "How do I add an application?"
];

/* Small, deliberate delays so replies feel like someone is answering:
   dots first, then the words appear one by one. Skipped for people who
   asked their system to reduce motion. */
const CHAT_MIN_THINK_MS = 1000;
const CHAT_WORD_DELAY_MS = 45;
const CHAT_MAX_REVEAL_MS = 2500;

const pause = ms => new Promise(resolve => setTimeout(resolve, ms));

function prefersReducedMotion() {
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

let chatHistory = [];
let chatBusy = false;
let chatStarted = false;

function addChatBubble(kind, text) {
    const bubble = document.createElement("div");

    bubble.className = `chat-bubble ${kind}`;
    bubble.textContent = text;
    chatMessages.appendChild(bubble);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    return bubble;
}

function addTypingBubble() {
    const bubble = document.createElement("div");

    bubble.className = "chat-bubble assistant typing";
    bubble.setAttribute("role", "status");
    bubble.setAttribute("aria-label", "The assistant is typing");

    for (let index = 0; index < 3; index += 1) {
        const dot = document.createElement("span");

        dot.className = "dot";
        bubble.appendChild(dot);
    }

    chatMessages.appendChild(bubble);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    return bubble;
}

/* Show a reply word by word. The full text is read out by screen readers
   only once it is complete (aria-busy while it is being written). */
async function revealReply(text) {
    const bubble = addChatBubble("assistant", "");

    if (prefersReducedMotion()) {
        bubble.textContent = text;
        return;
    }

    const parts = text.split(/(\s+)/);
    const words = parts.filter(part => part.trim()).length;
    const delay = Math.min(CHAT_WORD_DELAY_MS, CHAT_MAX_REVEAL_MS / Math.max(words, 1));
    let shown = "";

    bubble.setAttribute("aria-busy", "true");

    for (const part of parts) {
        shown += part;
        bubble.textContent = shown;
        chatMessages.scrollTop = chatMessages.scrollHeight;

        if (part.trim()) {
            await pause(delay);
        }
    }

    bubble.removeAttribute("aria-busy");
}

function addFeedbackRow(question, reply, meta) {
    const row = document.createElement("div");
    const label = document.createElement("span");

    row.className = "chat-feedback";
    label.textContent = "Was this helpful?";
    row.appendChild(label);

    [["up", "Helpful"], ["down", "Not helpful"]].forEach(([rating, text]) => {
        const button = document.createElement("button");

        button.type = "button";
        button.className = "chat-rate";
        button.textContent = text;
        button.setAttribute("aria-label", `${text}: rate this reply`);
        button.addEventListener("click", () => {
            sendFeedback(row, rating, question, reply, meta);
        });
        row.appendChild(button);
    });

    chatMessages.appendChild(row);
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

async function sendFeedback(row, rating, question, reply, meta) {
    row.querySelectorAll("button").forEach(button => {
        button.disabled = true;
    });

    try {
        await apiRequest("/ai/feedback", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                rating,
                message: question.slice(0, 500),
                reply: reply.slice(0, 2000),
                provider: (meta && meta.provider) || "",
                prompt_version: (meta && meta.prompt_version) || ""
            })
        });
        row.textContent = rating === "up"
            ? "Thanks! Glad it helped."
            : "Thanks, noted. This helps improve the answers.";
    } catch (error) {
        row.textContent = `Could not save feedback: ${error.message}`;
    }
}

function showChatSuggestions(items) {
    chatSuggestions.replaceChildren();

    items.slice(0, 4).forEach(text => {
        const chip = document.createElement("button");

        chip.type = "button";
        chip.className = "chat-chip";
        chip.textContent = text;
        chip.addEventListener("click", () => sendChatMessage(text));
        chatSuggestions.appendChild(chip);
    });

    // The chips take space from the message list, so keep the newest
    // message in view.
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function setChatBusy(busy) {
    chatBusy = busy;
    chatInput.disabled = busy;
    chatSend.disabled = busy;
}

async function sendChatMessage(text) {
    const message = text.trim();

    if (!message || chatBusy) {
        return;
    }

    addChatBubble("user", message);
    showChatSuggestions([]);
    chatInput.value = "";
    setChatBusy(true);

    const waiting = addTypingBubble();
    const startedAt = Date.now();

    try {
        const data = await apiRequest("/ai/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                message,
                history: chatHistory.slice(-CHAT_HISTORY_TURNS)
            })
        });
        const reply = data.result.reply;

        // A fast engine answers in milliseconds, which feels abrupt, so keep
        // the typing dots on screen for a moment. A slow model adds no wait.
        if (!prefersReducedMotion()) {
            await pause(Math.max(0, CHAT_MIN_THINK_MS - (Date.now() - startedAt)));
        }

        waiting.remove();
        await revealReply(reply);
        addFeedbackRow(message, reply, data.meta);
        showChatSuggestions(data.result.suggestions || []);
        chatHistory.push(
            { role: "user", content: message.slice(0, 1000) },
            { role: "assistant", content: reply.slice(0, 1000) }
        );
    } catch (error) {
        waiting.remove();
        addChatBubble("error", error.message);
    } finally {
        setChatBusy(false);
        chatInput.focus();
    }
}

function openChat() {
    chatWindow.hidden = false;
    chatLauncher.setAttribute("aria-expanded", "true");
    chatLauncher.setAttribute("aria-label", "Close the chat assistant");

    if (!chatStarted) {
        chatStarted = true;
        addChatBubble("assistant", CHAT_WELCOME);
        showChatSuggestions(CHAT_STARTERS);
    }

    chatInput.focus();
}

function closeChat() {
    chatWindow.hidden = true;
    chatLauncher.setAttribute("aria-expanded", "false");
    chatLauncher.setAttribute("aria-label", "Open the chat assistant");
    chatLauncher.focus();
}

chatLauncher.addEventListener("click", () => {
    if (chatWindow.hidden) {
        openChat();
    } else {
        closeChat();
    }
});

chatClose.addEventListener("click", closeChat);

chatForm.addEventListener("submit", event => {
    event.preventDefault();
    sendChatMessage(chatInput.value);
});

document.addEventListener("keydown", event => {
    if (event.key === "Escape" && !chatWindow.hidden) {
        closeChat();
    }
});
