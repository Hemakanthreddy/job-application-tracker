/* AI monitoring page. Everything is written with textContent, never HTML. */

const REFRESH_MS = 5000;

const el = id => document.getElementById(id);

let timer = null;

function formatMs(value) {
    return `${Math.round(value).toLocaleString()} ms`;
}

function formatNumber(value) {
    return Number(value).toLocaleString();
}

function setText(id, text) {
    el(id).textContent = text;
}

function cell(text, className) {
    const td = document.createElement("td");

    td.textContent = text;

    if (className) {
        td.className = className;
    }

    return td;
}

function tagCell(label, kind) {
    const td = document.createElement("td");
    const tag = document.createElement("span");

    tag.className = `tag ${kind}`;
    tag.textContent = label;
    td.appendChild(tag);

    return td;
}

function fillRows(bodyId, rows, columns) {
    const body = el(bodyId);

    body.replaceChildren();

    if (rows.length === 0) {
        const tr = document.createElement("tr");
        const td = cell(
            "No AI calls yet. Use the chat or the AI Assistant, then refresh.",
            "empty"
        );

        td.colSpan = columns;
        tr.appendChild(td);
        body.appendChild(tr);
        return;
    }

    rows.forEach(cells => {
        const tr = document.createElement("tr");

        cells.forEach(item => tr.appendChild(item));
        body.appendChild(tr);
    });
}

function groupRow(group) {
    return [
        cell(group.name),
        cell(formatNumber(group.calls)),
        cell(formatNumber(group.cache_hits)),
        cell(formatNumber(group.failures)),
        cell(group.avg_live_latency_ms ? formatMs(group.avg_live_latency_ms) : "-"),
        cell(formatNumber(group.input_tokens)),
        cell(formatNumber(group.output_tokens))
    ];
}

function recentRow(event) {
    const result = !event.success
        ? tagCell("failed", "failed")
        : event.cached
            ? tagCell("cached", "cached")
            : tagCell("ok", "ok");

    return [
        cell(event.at.replace("T", " ").replace("+00:00", "")),
        cell(event.task),
        cell(event.provider),
        cell(event.prompt_version),
        result,
        cell(event.cached ? "-" : formatMs(event.latency_ms)),
        cell(formatNumber(event.input_tokens + event.output_tokens))
    ];
}

function render(usage) {
    setText("stat-total", formatNumber(usage.total_calls));
    setText("stat-live", `${formatNumber(usage.live_calls)} reached the AI engine`);
    setText("stat-cache", `${usage.cache_hit_rate}%`);
    setText("stat-failures", `${usage.failure_rate}%`);
    setText("stat-failures-note", `${formatNumber(usage.failures)} failed calls`);
    setText("stat-avg", formatMs(usage.avg_live_latency_ms));
    setText("stat-p95", formatMs(usage.p95_live_latency_ms));
    setText("stat-max", `slowest: ${formatMs(usage.max_live_latency_ms)}`);
    setText(
        "stat-tokens",
        formatNumber(usage.input_tokens + usage.output_tokens)
    );
    setText(
        "stat-tokens-split",
        `${formatNumber(usage.input_tokens)} in / ${formatNumber(usage.output_tokens)} out`
    );

    fillRows("task-rows", usage.by_task.map(groupRow), 7);
    fillRows("provider-rows", usage.by_provider.map(groupRow), 7);
    fillRows("recent-rows", usage.recent.map(recentRow), 7);

    setText(
        "monitoring-note",
        `Counts cover the last ${formatNumber(usage.history_limit)} calls since `
        + `${usage.since.replace("T", " ").replace("+00:00", " UTC")} and reset `
        + "when the server restarts. Token counts come from the model when it "
        + "reports them, otherwise they are estimates (about 4 characters per "
        + "token). The text you send is never recorded."
    );
}

async function getJson(url) {
    const response = await fetch(url);

    if (!response.ok) {
        throw new Error(`Request failed (${response.status})`);
    }

    return response.json();
}

async function showEngine() {
    try {
        const status = await getJson("/ai/status");
        const model = status.model ? `, model ${status.model}` : "";

        setText(
            "engine-line",
            `Engine in use: ${status.engine} (${status.provider}${model}).`
        );
    } catch {
        setText("engine-line", "Engine in use: unknown.");
    }
}

function renderFeedback(feedback) {
    if (feedback.total === 0) {
        setText("stat-helpful", "-");
        setText("stat-helpful-note", "no ratings yet");
        return;
    }

    setText("stat-helpful", `${feedback.helpful_rate}%`);
    setText(
        "stat-helpful-note",
        `${formatNumber(feedback.helpful)} helpful, `
        + `${formatNumber(feedback.not_helpful)} not helpful`
    );
}

async function refresh() {
    const errorBox = el("load-error");

    try {
        const [usage, feedback] = await Promise.all([
            getJson("/ai/usage?recent=30"),
            getJson("/ai/feedback/summary")
        ]);

        render(usage);
        renderFeedback(feedback);
        errorBox.hidden = true;
    } catch (error) {
        errorBox.textContent = `Could not load usage data: ${error.message}`;
        errorBox.hidden = false;
    }
}

function schedule() {
    clearInterval(timer);
    timer = null;

    if (el("auto-refresh").checked) {
        timer = setInterval(() => {
            if (!document.hidden) {
                refresh();
            }
        }, REFRESH_MS);
    }
}

el("refresh-button").addEventListener("click", refresh);
el("auto-refresh").addEventListener("change", schedule);

showEngine();
refresh();
schedule();
