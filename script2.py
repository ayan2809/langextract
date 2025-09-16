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
    """Extract content from URL (HTML or PDF), including coordinates for PDFs"""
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

            text_with_coords = ""
            with pdfplumber.open(temp_pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    words = page.extract_words(x_tolerance=1, y_tolerance=1)
                    for word in words:
                        # Format with XML-like tags to pass structured data to the model
                        text_with_coords += f"<word x_pos='{word['x0']}' y_pos='{word['top']}'>{word['text']}</word> "
                    text_with_coords += "\n"  # Add newlines for page breaks or structure

            os.remove(temp_pdf_path)
            return text_with_coords.strip()
        else:
            # Handle HTML content
            soup = BeautifulSoup(response.content, 'html.parser')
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
    """Create the updated extraction prompt and examples for langextract"""

    extraction_prompt = """
Extract all headers, sub-headers, content, and supplementary text from the provided document. Follow these rules precisely:
1.  Create a SEPARATE JSON object for each piece of text.
2.  Classify each object's 'content_type' as 'header', 'sub-header', 'content', or 'supplementary'.
    -   'header': A main title or primary section heading.
    -   'sub-header': A secondary heading that falls under a main header.
    -   'content': The main body text under a header or sub-header.
    -   'supplementary': Footnotes, superscripts, or other explanatory notes.
3.  The 'insert_order' groups related text. A header and all its sub-headers, content, and notes should have the SAME 'insert_order'.
4.  The 'sub_content_order' sequences items within the same 'insert_order'. Start with 0 for the main header, then 1, 2, 3... for each subsequent sub-header, content, or note in the order they appear.
5.  If the input contains <word> tags, extract the 'x_pos' and 'y_pos' from the first word of the text. Otherwise, use 0.0.
6.  The JSON output should NOT contain a 'header' field. All text is captured in its own object.
7.  Always capture the source 'url'.
"""

    # Create example data for few-shot learning with the new 'sub-header' category.
    examples = [
        lx.data.ExampleData(
            text="""<word x_pos='50' y_pos='100'>Section</word> <word x_pos='105' y_pos='100'>1:</word> <word x_pos='130' y_pos='100'>Transaction</word> <word x_pos='200' y_pos='100'>Fees</word>
<word x_pos='50' y_pos='120'>Balance</word> <word x_pos='100' y_pos='120'>Transfers</word>
<word x_pos='50' y_pos='140'>The</word> <word x_pos='75' y_pos='140'>fee</word> <word x_pos='95' y_pos='140'>is</word> <word x_pos='110' y_pos='140'>5%</word> <word x_pos='130' y_pos='140'>of</word> <word x_pos='145' y_pos='140'>the</word> <word x_pos='165' y_pos='140'>transfer</word> <word x_pos='210' y_pos='140'>amount.¹</word>
<word x_pos='50' y_pos='160'>¹</word> <word x_pos='55' y_pos='160'>A</word> <word x_pos='65' y_pos='160'>minimum</word> <word x_pos='115' y_pos='160'>fee</word> <word x_pos='135' y_pos='160'>of</word> <word x_pos='150' y_pos='160'>$5</word> <word x_pos='165' y_pos='160'>applies.</word>""",
            extractions=[
                # Header
                lx.data.Extraction(
                    extraction_class="content_block",
                    extraction_text="<word x_pos='50' y_pos='100'>Section</word> <word x_pos='105' y_pos='100'>1:</word> <word x_pos='130' y_pos='100'>Transaction</word> <word x_pos='200' y_pos='100'>Fees</word>",
                    attributes={
                        "text": "Section 1: Transaction Fees",
                        "x_pos": 50.0, "y_pos": 100.0, "header_line_end": 0.0,
                        "sub_content_order": 0, "content_type": "header", "insert_order": 1,
                        "url": "http://example.com"
                    }
                ),
                # Sub-Header
                lx.data.Extraction(
                    extraction_class="content_block",
                    extraction_text="<word x_pos='50' y_pos='120'>Balance</word> <word x_pos='100' y_pos='120'>Transfers</word>",
                    attributes={
                        "text": "Balance Transfers",
                        "x_pos": 50.0, "y_pos": 120.0, "header_line_end": 0.0,
                        "sub_content_order": 1, "content_type": "sub-header", "insert_order": 1,
                        "url": "http://example.com"
                    }
                ),
                # Content
                lx.data.Extraction(
                    extraction_class="content_block",
                    extraction_text="<word x_pos='50' y_pos='140'>The</word> <word x_pos='75' y_pos='140'>fee</word> <word x_pos='95' y_pos='140'>is</word> <word x_pos='110' y_pos='140'>5%</word> <word x_pos='130' y_pos='140'>of</word> <word x_pos='145' y_pos='140'>the</word> <word x_pos='165' y_pos='140'>transfer</word> <word x_pos='210' y_pos='140'>amount.¹</word>",
                    attributes={
                        "text": "The fee is 5% of the transfer amount.¹",
                        "x_pos": 50.0, "y_pos": 140.0, "header_line_end": 0.0,
                        "sub_content_order": 2, "content_type": "content", "insert_order": 1,
                        "url": "http://example.com"
                    }
                ),
                # Supplementary
                lx.data.Extraction(
                    extraction_class="content_block",
                    extraction_text="<word x_pos='50' y_pos='160'>¹</word> <word x_pos='55' y_pos='160'>A</word> <word x_pos='65' y_pos='160'>minimum</word> <word x_pos='115' y_pos='160'>fee</word> <word x_pos='135' y_pos='160'>of</word> <word x_pos='150' y_pos='160'>$5</word> <word x_pos='165' y_pos='160'>applies.</word>",
                    attributes={
                        "text": "¹ A minimum fee of $5 applies.",
                        "x_pos": 50.0, "y_pos": 160.0, "header_line_end": 0.0,
                        "sub_content_order": 3, "content_type": "supplementary", "insert_order": 1,
                        "url": "http://example.com"
                    }
                )
            ]
        )
    ]

    return extraction_prompt, examples

def extract_content_with_langextract(text: str, url: str) -> List[Dict[str, Any]]:
    """Use langextract to extract structured content with the new format"""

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
            max_char_buffer=3000,
            extraction_passes=2
        )

        # Extract the results
        extractions = []
        if hasattr(result, 'extractions') and result.extractions:
            for extraction in result.extractions:
                if hasattr(extraction, 'attributes'):
                    attrs = extraction.attributes
                    # Create the structured output based on the new format
                    content_block = {
                        "text": attrs.get("text", ""),
                        "x_pos": float(attrs.get("x_pos", 0.0)),
                        "y_pos": float(attrs.get("y_pos", 0.0)),
                        "header_line_end": float(attrs.get("header_line_end", 0.0)),
                        "sub_content_order": int(attrs.get("sub_content_order", 0)),
                        "content_type": attrs.get("content_type", "content"),
                        "insert_order": int(attrs.get("insert_order", 1)),
                        "url": url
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
    safe_filename = "".join(c for c in filename_base if c.isalnum() or c in ('_', '-', '.')).rstrip('.')
    if len(safe_filename) < 3:
        safe_filename = parsed_url.netloc.replace('.', '_')
    return f"parsed-{safe_filename}-2.json"

def process_urls(urls: List[str], output_dir: str = "."):
    """Main function to process URLs and extract structured content"""

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for url in urls:
        print(f"Processing URL: {url}")

        raw_content = get_content_from_url(url)
        if not raw_content:
            print(f"No content extracted from {url}. Skipping.")
            continue

        extracted_data = extract_content_with_langextract(raw_content, url)

        if not extracted_data:
            print(f"No structured data extracted from {url}.")
            continue

        output_filename = generate_safe_filename(url)
        output_path = Path(output_dir) / output_filename

        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(extracted_data, f, ensure_ascii=False, indent=4)
            print(f"Successfully saved {len(extracted_data)} content blocks to {output_filename}")

        except Exception as e:
            print(f"Error saving data for {url}: {e}")

def main():
    """Main execution function"""

    target_urls = [
        # "https://sites.chase.com/services/creatives/pricingandterms.html/content/dam/pricingandterms/LGC61498.html",
        # "https://chase.com/personal/fees/total-checking",
        "https://chase.com/content/dam/card/rulesregulations/en/RPA0509_Web.pdf"
    ]

    process_urls(target_urls, output_dir="./extracted_content")
    print("Processing completed!")

if __name__ == "__main__":
    main()