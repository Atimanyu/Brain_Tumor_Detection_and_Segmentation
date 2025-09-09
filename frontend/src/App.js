import React, { useRef, useState } from "react";
import {
  Box,
  Typography,
  Button,
  TextField,
  Paper,
  Stack,
  Container,
} from "@mui/material";
import { CloudUpload as CloudUploadIcon, PictureAsPdf as PdfIcon } from "@mui/icons-material";
import axios from "axios";

function App() {
  const fileInputRef = useRef(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [patientName, setPatientName] = useState("");
  const [result, setResult] = useState("");
  const [pdfLink, setPdfLink] = useState("");
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);

  const handleUploadClick = () => fileInputRef.current.click();
  const handleFileChange = (e) => {
    if (e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      setPreview(URL.createObjectURL(file));
    }
  };

  const handleSubmit = async () => {
    if (!selectedFile) return alert("Please upload an MRI image");
    if (!patientName) return alert("Please enter patient name");

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("patient_id", patientName);

    try {
      setLoading(true);
      setResult("");
      setPdfLink("");

      const response = await axios.post("http://localhost:8000/predict/", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });

      setResult(response.data.prediction);
     setPdfLink(`http://localhost:8000/download/report_${patientName}.pdf`);

    } catch (err) {
      console.error(err);
      alert("Network error or backend not running");
    } finally {
      setLoading(false);
    }
  };

  return (
    <Box
      sx={{
        minHeight: "100vh",
        py: 6,
        background: "linear-gradient(180deg, #e6f0fa 0%, #ffffff 100%)",
        color: "#333",
      }}
    >
      <Container maxWidth="lg">
        <Typography
          variant="h3"
          fontWeight="bold"
          textAlign="center"
          mb={4}
          sx={{ color: "#0d3b66" }}
        >
          Brain Tumor Detector
        </Typography>

        <Paper
          elevation={8}
          sx={{
            display: { xs: "block", md: "flex" },
            p: 4,
            borderRadius: 3,
            bgcolor: "#ffffff",
            color: "#333",
            gap: 4,
          }}
        >
          {/* Left Panel */}
          <Box sx={{ flex: 1 }}>
            <Typography variant="h6" fontWeight="bold" mb={2}>
              Patient Info
            </Typography>
            <TextField
              label="Patient Name"
              fullWidth
              value={patientName}
              onChange={(e) => setPatientName(e.target.value)}
              sx={{ mb: 3, borderRadius: 2, bgcolor: "#f5f5f5" }}
            />

            <Stack direction="row" spacing={2} mb={3}>
              <Button
                variant="contained"
                startIcon={<CloudUploadIcon />}
                onClick={handleUploadClick}
                sx={{
                  flex: 1,
                  borderRadius: 2,
                  textTransform: "none",
                  bgcolor: "#0d9488",
                  "&:hover": { bgcolor: "#0a7d72" },
                }}
              >
                Upload MRI
              </Button>
              <Button
                variant="contained"
                onClick={handleSubmit}
                disabled={!selectedFile || !patientName || loading}
                sx={{
                  flex: 1,
                  borderRadius: 2,
                  textTransform: "none",
                  bgcolor: "#f97316",
                  "&:hover": { bgcolor: "#d65a0e" },
                }}
              >
                {loading ? "Predicting..." : "Predict"}
              </Button>
            </Stack>

            {selectedFile && (
              <Typography mb={2} sx={{ fontStyle: "italic" }}>
                Selected File: {selectedFile.name}
              </Typography>
            )}

            {pdfLink && (
              <Button
                variant="outlined"
                href={pdfLink}
                target="_blank"
                startIcon={<PdfIcon />}
                sx={{
                  mt: 2,
                  textTransform: "none",
                  borderRadius: 2,
                  borderColor: "#0d9488",
                  color: "#0d9488",
                  "&:hover": { bgcolor: "#d1f5f4" },
                }}
              >
                Download PDF Report
              </Button>
            )}

            <Box mt={4} p={2} sx={{ bgcolor: "#e0f2fe", borderRadius: 2 }}>
              <Typography variant="subtitle1" fontWeight="bold" mb={1}>
                Instructions
              </Typography>
              <Typography variant="body2" sx={{ lineHeight: 1.6 }}>
                1. Enter the patient's full name.<br />
                2. Upload a clear MRI scan (.jpg, .png, .jpeg, .dcm).<br />
                3. Click 'Predict' to get AI analysis and download the report.
              </Typography>
            </Box>
          </Box>

          {/* Right Panel */}
<Box
  sx={{
    flex: 1,
    display: "flex",
    flexDirection: "column",
    justifyContent: "center",
    alignItems: "center",
    minHeight: 200,
    textAlign: "center",
    gap: 2,
  }}
>
  <Typography variant="h6" fontWeight="bold" mb={2}>
    Prediction Result
  </Typography>

  {preview && (
    <Box
      component="img"
      src={preview}
      alt="Uploaded MRI"
      sx={{
        width: "100%",
        maxWidth: 300,
        height: "auto",
        borderRadius: 2,
        border: "2px solid #0d9488",
        mb: 2,
      }}
    />
  )}

  {result && (
    <Typography
      variant="h6"
      fontWeight="bold"
      sx={{
        color: result.includes("No Tumor") ? "#065f46" : "#b91c1c",
        padding: 1,
        borderRadius: 2,
        bgcolor: result.includes("No Tumor") ? "#d1fae5" : "#fee2e2",
        minWidth: "fit-content",
      }}
    >
      {result}
    </Typography>
  )}
</Box>

        </Paper>
      </Container>

      <input
        type="file"
        ref={fileInputRef}
        style={{ display: "none" }}
        onChange={handleFileChange}
        accept=".jpg,.png,.jpeg,.dcm"
      />
    </Box>
  );
}

export default App;