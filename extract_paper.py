import zipfile
import xml.etree.ElementTree as ET
import os

def extract_docx_text(docx_path):
    try:
        with zipfile.ZipFile(docx_path) as z:
            xml_content = z.read('word/document.xml')
        
        tree = ET.fromstring(xml_content)
        namespace = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        
        paragraphs = []
        for p in tree.findall('.//w:p', namespace):
            texts = [node.text for node in p.findall('.//w:t', namespace) if node.text]
            if texts:
                paragraphs.append("".join(texts))
        
        return "\n".join(paragraphs)
    except Exception as e:
        return f"Error: {e}"

paper_path = "Version 3.0 (1).docx"
if os.path.exists(paper_path):
    text = extract_docx_text(paper_path)
    with open("paper_extracted.txt", "w", encoding="utf-8") as f:
        f.write(text)
    print("Success: Extracted text to paper_extracted.txt")
else:
    print(f"Error: {paper_path} not found")
