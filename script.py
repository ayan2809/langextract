import os
import json
import requests
from bs4 import BeautifulSoup
import pdfplumber
from typing import List, Dict, Any
from dotenv import load_dotenv
import langextract as lx
from urllib.parse import urlparse
from pathlib import Path

# Load environment variables
load_dotenv()

# Configure OpenAI Authentication
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise ValueError("OPENAI_API_KEY environment variable must be set.")

def get_content_from_url(url: str) -> str:
    """Extract content from URL (HTML or PDF)"""
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
    try:
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        content_type = response.headers.get('content-type', '').lower()
        
        if 'pdf' in content_type or url.lower().endswith('.pdf'):
            # Handle PDF content
            temp_pdf_path = "temp_document.pdf"
            with open(temp_pdf_path, "wb") as f:
                f.write(response.content)
            
            text = ""
            with pdfplumber.open(temp_pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text(x_tolerance=1, y_tolerance=1)
                    if page_text:
                        text += page_text + "\n"
            
            # Clean up temp file
            os.remove(temp_pdf_path)
            return text.strip()
        else:
            # Handle HTML content
            soup = BeautifulSoup(response.content, 'html.parser')
            # Remove unwanted elements
            for element in soup(["script", "style", "nav", "footer", "header", "aside", "advertisement"]):
                element.decompose()
            return soup.get_text(separator='\n', strip=True)
            
    except requests.RequestException as e:
        print(f"Error fetching {url}: {e}")
        return ""
    except Exception as e:
        print(f"Error processing content from {url}: {e}")
        return ""

def create_extraction_prompt_and_examples():
    """Create the extraction prompt and examples for langextract"""
    
    extraction_prompt = """
Extract all headers, text, and associated metadata from the provided document. Follow these rules precisely:
1. A 'header' is a title or section heading. Join sub-headings to the main header with '##' seperator. All headers till that point are part of the same section.
2. Create a SEPARATE JSON object for the main text and EACH piece of supplementary text (like footnotes or superscripts).
3. The 'insert_order' groups a main text with its supplementary notes. It must be the SAME for all of them.
4. The 'sub_content_order' identifies the type of text. Use 0 for the main text. Use 1, 2, 3... for each supplementary text in the order they appear.
5. Set 'content_type' to 'content' for main text and 'supplementary' for the rest.
6. Always capture the source 'url'.
7. For every content, set x_pos, y_pos, and header_line_end from the parsed html or pdf pages. Use 0.0 if not available.
8. Extract content systematically, maintaining the document's logical structure and not missing any sections or notes.
"""

    # Create example data for few-shot learning
    examples = [
        lx.data.ExampleData(
            text="""Section 1: Account Fees
The monthly service fee is $15.¹ See our full price list for more.²
¹ Refer to our terms for details.
² Effective as of July 1st.

Section 2: Interest Rates
Current rates apply to all accounts.³
³ Subject to change without notice.""",
            extractions=[
                # Main content for Section 1
                lx.data.Extraction(
                    extraction_class="content_block",
                    extraction_text="The monthly service fee is $15.¹ See our full price list for more.²",
                    attributes={
                        "header": "Section 1: Account Fees",
                        "text": "The monthly service fee is $15.¹ See our full price list for more.²",
                        "x_pos": 0.0,
                        "y_pos": 0.0,
                        "header_line_end": 0.0,
                        "sub_content_order": 0,
                        "content_type": "content",
                        "insert_order": 1,
                        "url": "http://example.com"
                    }
                ),
                # Supplementary content 1 for Section 1
                lx.data.Extraction(
                    extraction_class="content_block",
                    extraction_text="¹ Refer to our terms for details.",
                    attributes={
                        "header": "Section 1: Account Fees",
                        "text": "¹ Refer to our terms for details.",
                        "x_pos": 0.0,
                        "y_pos": 0.0,
                        "header_line_end": 0.0,
                        "sub_content_order": 1,
                        "content_type": "supplementary",
                        "insert_order": 1,
                        "url": "http://example.com"
                    }
                ),
                # Supplementary content 2 for Section 1
                lx.data.Extraction(
                    extraction_class="content_block",
                    extraction_text="² Effective as of July 1st.",
                    attributes={
                        "header": "Section 1: Account Fees",
                        "text": "² Effective as of July 1st.",
                        "x_pos": 0.0,
                        "y_pos": 0.0,
                        "header_line_end": 0.0,
                        "sub_content_order": 2,
                        "content_type": "supplementary",
                        "insert_order": 1,
                        "url": "http://example.com"
                    }
                ),
                # Main content for Section 2
                lx.data.Extraction(
                    extraction_class="content_block",
                    extraction_text="Current rates apply to all accounts.³",
                    attributes={
                        "header": "Section 2: Interest Rates",
                        "text": "Current rates apply to all accounts.³",
                        "x_pos": 0.0,
                        "y_pos": 0.0,
                        "header_line_end": 0.0,
                        "sub_content_order": 0,
                        "content_type": "content",
                        "insert_order": 2,
                        "url": "http://example.com"
                    }
                ),
                # Supplementary content for Section 2
                lx.data.Extraction(
                    extraction_class="content_block",
                    extraction_text="³ Subject to change without notice.",
                    attributes={
                        "header": "Section 2: Interest Rates",
                        "text": "³ Subject to change without notice.",
                        "x_pos": 0.0,
                        "y_pos": 0.0,
                        "header_line_end": 0.0,
                        "sub_content_order": 1,
                        "content_type": "supplementary",
                        "insert_order": 2,
                        "url": "http://example.com"
                    }
                )
            ]
        )
    ]
    
    return extraction_prompt, examples

def extract_content_with_langextract(text: str, url: str) -> List[Dict[str, Any]]:
    """Use langextract to extract structured content"""
    
    prompt, examples = create_extraction_prompt_and_examples()
    
    try:
        # Configure for OpenAI
        result = lx.extract(
            text_or_documents=text,
            prompt_description=prompt,
            examples=examples,
            model_id="gpt-4o",
            api_key=openai_api_key,
            fence_output=True,
            use_schema_constraints=False,
            temperature=0.1,
            max_char_buffer=2000,
            extraction_passes=2
        )
        
        # Extract the results
        extractions = []
        if hasattr(result, 'extractions') and result.extractions:
            for extraction in result.extractions:
                if hasattr(extraction, 'attributes'):
                    attrs = extraction.attributes
                    # Ensure URL is set correctly
                    attrs['url'] = url
                    
                    # Create the structured output
                    content_block = {
                        "header": attrs.get("header", ""),
                        "text": attrs.get("text", ""),
                        "x_pos": float(attrs.get("x_pos", 0.0)),
                        "y_pos": float(attrs.get("y_pos", 0.0)),
                        "header_line_end": float(attrs.get("header_line_end", 0.0)),
                        "sub_content_order": int(attrs.get("sub_content_order", 0)),
                        "content_type": attrs.get("content_type", "content"),
                        "insert_order": int(attrs.get("insert_order", 1)),
                        "url": attrs.get("url", url)
                    }
                    extractions.append(content_block)
        
        return extractions
        
    except Exception as e:
        print(f"Error during langextract processing: {e}")
        return []

def generate_safe_filename(url: str) -> str:
    """Generate a safe filename from URL"""
    parsed_url = urlparse(url)
    filename_base = os.path.basename(parsed_url.path) or parsed_url.netloc
    
    # Remove or replace unsafe characters
    safe_filename = "".join(c for c in filename_base if c.isalnum() or c in ('_', '-', '.')).rstrip('.')
    
    # If filename is empty or too short, use domain
    if len(safe_filename) < 3:
        safe_filename = parsed_url.netloc.replace('.', '_')
    
    return f"parsed-{safe_filename}.json"

def process_urls(urls: List[str], output_dir: str = "."):
    """Main function to process URLs and extract structured content"""
    
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    for url in urls:
        print(f"Processing URL: {url}")
        
        # Extract raw content
        raw_content = get_content_from_url(url)
        if not raw_content:
            print(f"No content extracted from {url}. Skipping.")
            continue
        
        # Extract structured content using langextract
        extracted_data = extract_content_with_langextract(raw_content, url)
        
        if not extracted_data:
            print(f"No structured data extracted from {url}.")
            continue
        
        # Generate output filename
        output_filename = generate_safe_filename(url)
        output_path = Path(output_dir) / output_filename
        
        # Save to JSON file
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(extracted_data, f, ensure_ascii=False, indent=4)
            
            print(f"Successfully saved {len(extracted_data)} content blocks to {output_filename}")
            
        except Exception as e:
            print(f"Error saving data for {url}: {e}")

def main():
    """Main execution function"""
    
    # List of URLs to process
    target_urls = [
        "https://sites.chase.com/services/creatives/pricingandterms.html/content/dam/pricingandterms/LGC61498.html",
        # "https://chase.com/content/dam/card/rulesregulations/en/RPA0509_Web.pdf",
        # "https://chase.com/personal/fees/total-checking",
        # "https://chase.com/content/dam/chase-ux/documents/personal/checking/ABSF-en.pdf"
    ]
    
    # Process all URLs
    process_urls(target_urls, output_dir="./extracted_content")
    print("Processing completed!")

if __name__ == "__main__":
    main()
