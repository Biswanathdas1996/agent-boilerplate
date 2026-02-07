"""
PDF export tool using ReportLab
"""
from langchain.tools import tool
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from datetime import datetime
import os


@tool
def export_to_pdf(content: str, filename: str = None) -> str:
    """
    Export text content to a PDF file.
    
    Args:
        content: The text content to export to PDF
        filename: Optional filename for the PDF (without .pdf extension). 
                 If not provided, uses timestamp
        
    Returns:
        A message indicating success or failure with the file path
    """
    try:
        # Create output directory if it doesn't exist
        output_dir = "outputs"
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate filename if not provided
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"export_{timestamp}"
        
        # Remove .pdf extension if provided
        filename = filename.replace(".pdf", "")
        
        filepath = os.path.join(output_dir, f"{filename}.pdf")
        
        # Create PDF
        doc = SimpleDocTemplate(filepath, pagesize=letter)
        story = []
        
        # Set up styles
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=16,
            spaceAfter=30,
        )
        body_style = styles['BodyText']
        
        # Add title
        title = Paragraph(f"Export - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", title_style)
        story.append(title)
        story.append(Spacer(1, 0.2 * inch))
        
        # Add content (split by paragraphs)
        paragraphs = content.split('\n')
        for para in paragraphs:
            if para.strip():
                p = Paragraph(para.strip(), body_style)
                story.append(p)
                story.append(Spacer(1, 0.1 * inch))
        
        # Build PDF
        doc.build(story)
        
        return f"Successfully exported to PDF: {filepath}"
    
    except Exception as e:
        return f"Error exporting to PDF: {str(e)}"
