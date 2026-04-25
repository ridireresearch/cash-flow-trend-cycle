from pypdf import PdfReader

reader = PdfReader("paper.pdf")
text = ""
for i, page in enumerate(reader.pages):
    text += f"\n--- PAGE {i+1} ---\n"
    text += page.extract_text()

with open("paper.txt", "w") as f:
    f.write(text)
