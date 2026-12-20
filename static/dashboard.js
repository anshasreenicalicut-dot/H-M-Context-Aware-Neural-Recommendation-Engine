
const $ = (id) => document.getElementById(id);

const form = $("recommendForm");
const grid = $("productGrid");
const message = $("message");

let selectedMode = "existing";
let requestController = null;

// ==========================================
// MESSAGE HANDLING
// ==========================================

function showMessage(text, type = "") {
    message.textContent = text;
    message.className = "message" + (type ? " " + type : "");
}

function setStatus(el, text, ok = null) {
    el.textContent = text;
    el.classList.toggle("muted", ok !== true);
}

// ==========================================
// RESPONSE HELPERS
// ==========================================

function normalizeItems(data) {
    if (Array.isArray(data)) return data;

    for (const key of [
        "recommendations",
        "items",
        "results",
        "article_ids",
        "recommended_items"
    ]) {
        if (Array.isArray(data?.[key])) {
            return data[key];
        }
    }

    return [];
}

function pick(obj, keys, fallback = "") {
    for (const key of keys) {
        if (
            obj &&
            obj[key] !== undefined &&
            obj[key] !== null &&
            obj[key] !== ""
        ) {
            return obj[key];
        }
    }

    return fallback;
}

function formatScore(value) {
    const score = Number(value);
    return Number.isFinite(score) ? score.toFixed(4) : "N/A";
}

// ==========================================
// PRODUCT CARD CREATION
// ==========================================

function createProductCard(raw, index) {
    const item = typeof raw === "object" && raw !== null
        ? raw
        : { article_id: raw };

    // Your API returns metadata inside product.
    const product = item.product || item;

    const articleId = pick(
        product,
        ["article_id", "articleId", "id"],
        pick(item, ["article_id", "articleId", "id"], "Unknown")
    );

    const name = pick(
        product,
        ["product_type_name", "product_name", "name"],
        "Fashion item"
    );

    const group = pick(
        product,
        ["product_group_name", "garment_group_name"],
        "Fashion"
    );

    const colour = pick(
        product,
        ["colour_group_name", "colour", "color"],
        "Not specified"
    );

    const garment = pick(
        product,
        ["garment_group_name"],
        ""
    );

    const collection = pick(
        product,
        ["index_name"],
        ""
    );

    const rank = Number(item.rank) || index + 1;
    const score = formatScore(item.score);

    const card = document.createElement("article");
    card.className = "product-card";

    // Product visual placeholder
    const visual = document.createElement("div");
    visual.className = "product-visual";

    const visualLabel = document.createElement("span");
    visualLabel.className = "visual-label";
    visualLabel.textContent = "H&M";

    const categoryLabel = document.createElement("span");
    categoryLabel.className = "visual-category";
    categoryLabel.textContent = name.toUpperCase();

    const rankLabel = document.createElement("span");
    rankLabel.className = "rank";
    rankLabel.textContent = `#${rank}`;

    visual.append(visualLabel, categoryLabel, rankLabel);

    // Product information
    const title = document.createElement("h3");
    title.textContent = name;

    const category = document.createElement("p");
    category.className = "product-category";
    category.textContent = group;

    const colourInfo = document.createElement("p");
    colourInfo.textContent = `Colour: ${colour}`;

    const article = document.createElement("p");
    article.className = "article";
    article.textContent = `Article ID: ${articleId}`;

    const scoreBox = document.createElement("div");
    scoreBox.className = "score-box";

    const scoreLabel = document.createElement("span");
    scoreLabel.textContent = "FAISS similarity";

    const scoreValue = document.createElement("strong");
    scoreValue.textContent = score;

    scoreBox.append(scoreLabel, scoreValue);

    card.append(
        visual,
        title,
        category,
        colourInfo,
        article
    );

    if (garment || collection) {
        const extra = document.createElement("p");
        extra.className = "product-extra";
        extra.textContent = [garment, collection]
            .filter(Boolean)
            .join(" · ");
        card.append(extra);
    }

    card.append(scoreBox);

    return card;
}

// ==========================================
// PRODUCT GRID
// ==========================================

function renderItems(items) {
    grid.replaceChildren();

    if (!items.length) return;

    const fragment = document.createDocumentFragment();

    items.forEach((item, index) => {
        fragment.appendChild(createProductCard(item, index));
    });

    grid.appendChild(fragment);
}

// ==========================================
// API HEALTH CHECK
// ==========================================

async function checkHealth() {
    try {
        const response = await fetch("/health", {
            cache: "no-store"
        });

        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }

        const health = await response.json();

        setStatus(
            $("apiStatus"),
            "● API online",
            true
        );

        const redisOk =
            health.redis === "connected" ||
            health.redis_connected === true;

        setStatus(
            $("redisStatus"),
            redisOk ? "Redis connected" : "Redis unavailable",
            redisOk
        );

        const vectorCount = Number(
            health.faiss_vectors ??
            health.indexed_articles ??
            health.index_size ??
            0
        );

        const faissOk =
            health.faiss === "connected" ||
            vectorCount > 0;

        setStatus(
            $("indexStatus"),
            faissOk
                ? `FAISS connected · ${vectorCount.toLocaleString()} articles`
                : "FAISS unavailable",
            faissOk
        );

        console.log("Engine health:", health);

    } catch (error) {
        console.error("Health check failed:", error);

        setStatus($("apiStatus"), "● API unavailable", false);
        setStatus($("redisStatus"), "Redis status unknown", false);
        setStatus($("indexStatus"), "FAISS status unknown", false);
    }
}

// ==========================================
// CUSTOMER MODE SELECTION
// ==========================================

document.querySelectorAll(".quick").forEach(button => {
    button.addEventListener("click", () => {
        document.querySelectorAll(".quick").forEach(btn => {
            btn.classList.remove("active");
        });

        button.classList.add("active");

        selectedMode = button.dataset.mode;

        const hints = {
            existing:
                "Existing customer: enter a customer ID stored in Redis.",

            new:
                "New customer recommendations require a cold-start backend endpoint. This functionality is not yet implemented.",

            unknown:
                "Unknown customer recommendations require a fallback recommendation endpoint. This functionality is not yet implemented."
        };

        $("modeHint").textContent = hints[selectedMode];

        if (selectedMode !== "existing") {
            showMessage(
                `${selectedMode === "new" ? "New customer" : "Unknown customer"} mode is not yet supported by the current backend.`,
                "error"
            );
        } else {
            showMessage(
                "Enter an existing customer ID and click Recommend."
            );
        }
    });
});

// ==========================================
// RECOMMENDATION REQUEST
// ==========================================

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    if (selectedMode !== "existing") {
        showMessage(
            "This mode needs backend implementation. Existing customer mode is currently supported.",
            "error"
        );
        return;
    }

    const customerId = $("customerId").value.trim();
    const topK = Number($("topK").value);

    if (!customerId) {
        showMessage("Please enter a customer ID.", "error");
        return;
    }

    if (requestController) {
        requestController.abort();
    }

    requestController = new AbortController();

    const button = $("recommendButton");
    const start = performance.now();

    button.disabled = true;
    button.textContent = "Generating...";

    grid.replaceChildren();

    $("latency").textContent = "Calculating...";
    $("strategyTag").textContent = "Processing";
    $("resultsTitle").textContent = "Generating recommendations";
    $("customerCaption").textContent = customerId;

    showMessage("Retrieving personalized fashion recommendations...");

    try {
        const response = await fetch("/recommend", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "Accept": "application/json"
            },
            body: JSON.stringify({
                customer_id: customerId,
                top_k: topK
            }),
            signal: requestController.signal
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                typeof data.detail === "string"
                    ? data.detail
                    : JSON.stringify(data.detail || data)
            );
        }

        const items = normalizeItems(data);

        const elapsed = performance.now() - start;

        $("latency").textContent =
            `${elapsed.toFixed(2)} ms`;

        $("strategyTag").textContent =
            data.strategy || "Personalized recommendations";

        $("resultsTitle").textContent =
            "Recommended for this customer";

        if (!items.length) {
            showMessage(
                "The API returned successfully but no recommendation items were found.",
                "error"
            );
            return;
        }

        renderItems(items);

        $("customerCaption").textContent =
            `Customer: ${customerId} · ${items.length} recommendations · ${data.embedding_dimension ?? "N/A"}D embeddings`;

        showMessage(
            `Successfully generated ${items.length} personalized recommendations using ${data.strategy || "the recommendation engine"}.`,
            "success"
        );

        console.log("Recommendation response:", data);

    } catch (error) {
        if (error.name === "AbortError") return;

        console.error("Recommendation error:", error);

        $("strategyTag").textContent = "Request failed";

        $("latency").textContent =
            `${(performance.now() - start).toFixed(2)} ms`;

        showMessage(
            error.message || "Unable to retrieve recommendations.",
            "error"
        );

    } finally {
        button.disabled = false;
        button.textContent = "Recommend";
        requestController = null;
    }
});

// ==========================================
// INITIALIZATION
// ==========================================

checkHealth();

setInterval(checkHealth, 30000);

console.log(
    "H&M Context-Aware Recommendation Dashboard initialized."
);
