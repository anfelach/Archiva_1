import fitz # PyMuPDF
import re

def search_pdf_for_thresholds(pdf_path, keywords, out_file):
    out_file.write(f"\n--- Searching {pdf_path} ---\n")
    try:
        doc = fitz.open(pdf_path)
        
        for keyword in keywords:
            found = False
            for page_num in range(len(doc)):
                page = doc[page_num]
                text = page.get_text()
                
                if keyword in text:
                    lines = text.split('\n')
                    for i, line in enumerate(lines):
                        if keyword in line:
                            start_idx = max(0, i - 1)
                            end_idx = min(len(lines), i + 2)
                            context = " ".join([l.strip() for l in lines[start_idx:end_idx] if l.strip()])
                            context = re.sub(' +', ' ', context)
                            context = context.encode('ascii', 'ignore').decode('ascii')
                            
                            # Basic heuristic: ignore if the context is too short or just a number
                            if len(context) > 30 and ("mg/dL" in context or "%" in context or "mmol/L" in context or "pressure" in context.lower() or "hypertension" in context.lower() or "stage" in context.lower() or "cholesterol" in context.lower() or "diabetes" in context.lower() or "glucose" in context.lower() or "hba1c" in context.lower() or "a1c" in context.lower()):
                                out_file.write(f"- [Page {page_num + 1}] Found threshold **{keyword}**:\n")
                                out_file.write(f"  > \"{context}\"\n\n")
                                found = True
                                break 
                if found:
                    break
        doc.close()
    except Exception as e:
        out_file.write(f"Error reading {pdf_path}: {e}\n")

if __name__ == "__main__":
    with open("tmp_citations_output_full.txt", "w", encoding="utf-8") as f:
        # Diabetes Thresholds
        search_pdf_for_thresholds(
            "data/raw/diabetes/ADA/ADA_DIA_001.pdf", 
            ["6.5%", "5.7", "6.4", "126", "100", "125", "200", "140", "199"], f
        )
        # Hypertension Thresholds
        search_pdf_for_thresholds(
            "data/raw/hypertension/AHA/AHA_HTN_002.pdf", 
            ["130", "140", "180", "120", "80", "90"], f
        )
        search_pdf_for_thresholds(
            "data/raw/hypertension/AHA/AHA_HTN_001.pdf", 
            ["130", "140", "180", "120", "80", "90"], f
        )
        # Cholesterol Thresholds
        search_pdf_for_thresholds(
            "data/raw/cholesterol/AHA_ACC/AHAACC_CHOL_001.pdf", 
            ["190", "160", "159", "130", "40", "60", "500", "200", "499", "150"], f
        )
