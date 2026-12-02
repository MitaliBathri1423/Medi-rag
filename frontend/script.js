
// ==========================================
// 1. DOM ELEMENT REFERENCES
// ==========================================

const userInput = document.getElementById("user-input");
const sendBtn = document.getElementById("send-btn");
const chatMessages = document.getElementById("chat-messages");
const suggestionButtons = document.querySelectorAll(".suggestion-btn");


// ==========================================
// 2. ADD MESSAGE TO CHAT
// ==========================================

function addMessage(message, sender) {

    const messageElement = document.createElement("div");
    messageElement.classList.add("message", sender);

    const contentElement = document.createElement("div");
    contentElement.classList.add("message-content");

    contentElement.textContent = message;

    messageElement.appendChild(contentElement);
    chatMessages.appendChild(messageElement);

    chatMessages.scrollTop = chatMessages.scrollHeight;

}


// ==========================================
// 3. SHOW LOADING INDICATOR
// ==========================================

function showLoading() {

    const loadingElement = document.createElement("div");

    loadingElement.id = "loading-indicator";
    loadingElement.classList.add("message", "bot");

    const contentElement = document.createElement("div");

    contentElement.classList.add("message-content");
    contentElement.textContent = "Thinking...";

    loadingElement.appendChild(contentElement);
    chatMessages.appendChild(loadingElement);

    chatMessages.scrollTop = chatMessages.scrollHeight;

}


// ==========================================
// 4. REMOVE LOADING INDICATOR
// ==========================================

function removeLoading() {

    const loadingElement = document.getElementById("loading-indicator");

    if (loadingElement) {
        loadingElement.remove();
    }

}


// ==========================================
// 5. CALL FASTAPI BACKEND
// ==========================================

async function getAIResponse(question) {

    const response = await fetch("http://127.0.0.1:8000/chat", {

        method: "POST",

        headers: {
            "Content-Type": "application/json"
        },

        body: JSON.stringify({
            question: question
        })

    });

    if (!response.ok) {

        const errorData = await response.json();

        throw new Error(
            errorData.detail || "API request failed"
        );

    }

    return await response.json();

}


// ==========================================
// 6. HANDLE MESSAGE SUBMISSION
// ==========================================

async function sendMessage() {

    const question = userInput.value.trim();

    // Ignore empty messages
    if (!question) {
        return;
    }

    // Display user message
    addMessage(question, "user");

    // Clear input
    userInput.value = "";

    // Disable button while processing
    sendBtn.disabled = true;

    // Show loading indicator
    showLoading();

    try {

        // Call actual RAG backend
        const response = await getAIResponse(question);

        removeLoading();

        // Display generated answer
        addMessage(response.answer, "bot");

        // // Display retrieved source pages
        // if (response.sources && response.sources.length > 0) {

        //     addMessage(
        //         "Source Pages: " + response.sources.join(", "),
        //         "sources"
        //     );

        // }

    } catch (error) {

        removeLoading();

        addMessage(
            "Something went wrong: " + error.message,
            "bot"
        );

        console.error("Chat error:", error);

    } finally {

        sendBtn.disabled = false;
        userInput.focus();

    }

}


// ==========================================
// 7. SEND BUTTON EVENT
// ==========================================

sendBtn.addEventListener("click", sendMessage);


// ==========================================
// 8. ENTER KEY EVENT
// ==========================================

userInput.addEventListener("keydown", function(event) {

    if (event.key === "Enter" && !event.shiftKey) {

        event.preventDefault();

        sendMessage();

    }

});


// ==========================================
// 9. SUGGESTED QUESTION EVENTS
// ==========================================

suggestionButtons.forEach(button => {

    button.addEventListener("click", function() {

        userInput.value = button.textContent.trim();

        sendMessage();

    });

});
