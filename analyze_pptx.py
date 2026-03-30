import zipfile
import xml.etree.ElementTree as ET
import os

def extract_pptx_data(pptx_path):
    try:
        with zipfile.ZipFile(pptx_path) as z:
            # Get list of slides
            slide_files = [f for f in z.namelist() if f.startswith('ppt/slides/slide') and f.endswith('.xml')]
            slide_files.sort(key=lambda x: int(''.join(filter(str.isdigit, x))))
            
            namespaces = {
                'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
                'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
                'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
            }
            
            slides_data = []
            for slide_file in slide_files:
                xml_content = z.read(slide_file)
                tree = ET.fromstring(xml_content)
                
                texts = []
                for t in tree.findall('.//a:t', namespaces):
                    if t.text:
                        texts.append(t.text)
                
                # Check for images (blip objects)
                images = tree.findall('.//a:blip', namespaces)
                
                slides_data.append({
                    'slide': slide_file,
                    'text': " ".join(texts),
                    'image_count': len(images)
                })
            
            return slides_data
    except Exception as e:
        return f"Error: {e}"

pptx_path = "data/IEM_ICDC_2026_Enhanced_Presentation.pptx"
if os.path.exists(pptx_path):
    data = extract_pptx_data(pptx_path)
    with open("pptx_analysis.txt", "w", encoding="utf-8") as f:
        for slide in data:
            f.write(f"--- {slide['slide']} ---\n")
            f.write(f"Images: {slide['image_count']}\n")
            f.write(f"Text: {slide['text']}\n\n")
    print("Success: Extracted PPTX data to pptx_analysis.txt")
else:
    print(f"Error: {pptx_path} not found")
