const imageInput = document.getElementById("imageInput");
const uploadBtn = document.getElementById("uploadBtn");
const uploadStatus = document.getElementById("uploadStatus");
const preview = document.getElementById("preview");

let imageUploaded = false;

uploadBtn.addEventListener("click", async () => {
    const file = imageInput.files[0];

    if (!file) {
        alert("Please select an image first.");
        return;
    }

    const formData = new FormData();
    formData.append("image", file);

    uploadBtn.disabled = true;
    uploadStatus.textContent = "Uploading...";

    try {
        const response = await fetch("/api/upload", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) throw new Error(data.error);

        imageUploaded = true;
        preview.src = data.image;
        preview.style.display = "block";
        uploadStatus.textContent = "Image uploaded successfully!";
    } catch (error) {
        uploadStatus.textContent = error.message;
    } finally {
        uploadBtn.disabled = false;
    }
});

async function runAction(action) {
    if (!imageUploaded) {
        alert("Please upload an image first.");
        return;
    }

    let section = "results6";
    if (["original", "grayscale", "binary", "binary100",
         "resize300", "resize150", "rotate90", "rotate180"].includes(action)) {
        section = "results4";
    } else if (["pltHist", "manualHist", "calcHist", "colorHist",
                "maskedHist", "hist16", "topHist", "verifyHist"].includes(action)) {
        section = "results5";
    } else if (["dctSpectrum", "dctCompress"].includes(action)) {
        section = "results8";
    } else if (["dwtSingle", "dwtSingleRec", "dwtMulti", "dwtMultiRec"].includes(action)) {
        section = "results9";
    }

    const bodyData = { action };

    if (action === "dctCompress") {
        bodyData.threshold = Number(document.getElementById("dctThreshold").value);
    }

    if (["dwtSingle", "dwtSingleRec", "dwtMulti", "dwtMultiRec"].includes(action)) {
        bodyData.wavelet = document.getElementById("waveletType").value;
        bodyData.level = Number(document.getElementById("waveletLevel").value);
    }

    const container = document.getElementById(section);
    container.innerHTML = "<p>Processing image...</p>";

    try {
        const response = await fetch("/api/run", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(bodyData)
        });

        const data = await response.json();

        if (!response.ok) throw new Error(data.error);

        container.innerHTML = "";

        if (data.results) {
            data.results.forEach(item => {
                const card = document.createElement("div");
                card.className = "result-card";

                const title = document.createElement("h3");
                title.textContent = item.title;
                card.appendChild(title);

                if (item.image) {
                    const img = document.createElement("img");
                    img.src = item.image;
                    img.alt = item.title;
                    card.appendChild(img);
                }

                if (item.text) {
                    const p = document.createElement("p");
                    p.textContent = item.text;
                    card.appendChild(p);
                }

                container.appendChild(card);
            });
        }

        if (data.message) {
            const message = document.createElement("p");
            message.textContent = data.message;
            container.prepend(message);
        }

    } catch (error) {
        container.textContent = "Error: " + error.message;
    }
}

document.querySelectorAll("[data-action]").forEach(button => {
    button.addEventListener("click", () => {
        runAction(button.dataset.action);
    });
});

document.getElementById("convertBtn").addEventListener("click", async () => {
    const r = Number(document.getElementById("red").value);
    const g = Number(document.getElementById("green").value);
    const b = Number(document.getElementById("blue").value);

    if ([r, g, b].some(v => !Number.isInteger(v) || v < 0 || v > 255)) {
        alert("RGB values must be integers between 0 and 255.");
        return;
    }

    try {
        const response = await fetch("/api/convert", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ r, g, b })
        });

        const data = await response.json();

        if (!response.ok) throw new Error(data.error);

        document.getElementById("converterResult").textContent =
            `CMYK: C=${data.c}, M=${data.m}, Y=${data.y}, K=${data.k}`;
    } catch (error) {
        document.getElementById("converterResult").textContent =
            error.message;
    }
});