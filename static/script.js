
async function analyzeFeedback() {

    const feedback = document
        .getElementById("feedback")
        .value.trim();

    const button = document.getElementById("analyzeBtn");

    const message = document.getElementById("message");

    const results = document.getElementById("results");


    if (!feedback) {

        message.textContent = "Please enter feedback first!";

        message.style.color = "red";

        return;

    }


    button.disabled = true;

    button.textContent = "Analyzing...";

    message.textContent = "AI model is analyzing your feedback...";

    message.style.color = "#2563eb";


    try {

        const response = await fetch("/predict", {

            method: "POST",

            headers: {

                "Content-Type": "application/json"

            },

            body: JSON.stringify({

                feedback: feedback

            })

        });


        const data = await response.json();


        if (!response.ok) {

            throw new Error(
                data.error || "Something went wrong"
            );

        }


        // Display predictions

        document.getElementById("sentiment").textContent =
            data.sentiment;

        document.getElementById("complaint").textContent =
            data.complaint_type;

        document.getElementById("priority").textContent =
            data.priority;


        // Display confidence scores

        document.getElementById("sentimentConfidence").textContent =
            "Confidence: " + data.confidence.sentiment + "%";

        document.getElementById("complaintConfidence").textContent =
            "Confidence: " + data.confidence.complaint_type + "%";

        document.getElementById("priorityConfidence").textContent =
            "Confidence: " + data.confidence.priority + "%";


        results.style.display = "block";

        message.textContent = "Analysis completed successfully!";

        message.style.color = "green";


    }

    catch (error) {

        message.textContent = error.message;

        message.style.color = "red";

    }

    finally {

        button.disabled = false;

        button.textContent = "Analyze Feedback";

    }

}
