"""Synthetic sample contracts for software testing only (not legal templates)."""
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
ss=getSampleStyleSheet()
T=ParagraphStyle("t",parent=ss["Title"],fontSize=15,spaceAfter=10)
B=ParagraphStyle("b",parent=ss["Normal"],fontName="Times-Roman",fontSize=10.5,leading=14.5,spaceAfter=7)
H=ParagraphStyle("h",parent=B,fontName="Times-Bold",spaceBefore=4,spaceAfter=3)
def build(path,title,pre,clauses,sign):
    def deco(c,d):
        c.saveState(); c.setFont("Helvetica",8); c.drawString(20*mm,A4[1]-12*mm,"SYNTHETIC SAMPLE - FOR SOFTWARE TESTING ONLY")
        c.drawRightString(A4[0]-20*mm,12*mm,f"Page {d.page}"); c.restoreState()
    doc=SimpleDocTemplate(path,pagesize=A4,leftMargin=22*mm,rightMargin=22*mm,topMargin=22*mm,bottomMargin=20*mm)
    s=[Paragraph(title,T),Paragraph(pre,B),Spacer(1,4)]
    for i,(h,body) in enumerate(clauses,1):
        s.append(Paragraph(f"{i}. {h.upper()}",H))
        for j,para in enumerate(body,1): s.append(Paragraph(f"{i}.{j} {para}",B))
    s+= [Spacer(1,8),Paragraph("IN WITNESS WHEREOF the parties have signed this Agreement on the date first written above.",B),Spacer(1,20),Paragraph(sign,B)]
    doc.build(s,onFirstPage=deco,onLaterPages=deco)

build("contracts/raw/sample_tenancy.pdf","RESIDENTIAL TENANCY AGREEMENT",
 "This Tenancy Agreement is made on [DATE] at Lahore between [LANDLORD NAME] (the 'Landlord') and [TENANT NAME] (the 'Tenant'). The Landlord is the owner of the residential house described in Schedule A and the Tenant wishes to rent it.",
 [("Term and Rent",["The tenancy shall commence on 1 January and continue for eleven months. The Tenant shall pay monthly rent of PKR 85,000 on or before the fifth day of each month.","The Landlord may increase the rent at any time by giving notice, and the Tenant shall pay the increased rent from the next month."]),
  ("Security Deposit",["The Tenant has paid a security deposit of PKR 255,000. The deposit shall be forfeited in full if the Tenant vacates the premises before the end of the term, whatever the reason.","The deposit shall not be refunded until the Landlord is satisfied with the condition of the premises, which shall be decided by the Landlord alone."]),
  ("Use of Premises",["The premises shall be used for residential purposes only. The Tenant shall not sublet or part with possession of any portion without the written consent of the Landlord."]),
  ("Repairs and Damage",["The Tenant shall be liable for all damage, loss and repairs of every kind to the premises and its contents, without any limit, whether or not caused by the Tenant.","Structural repairs shall be the responsibility of the Landlord."]),
  ("Termination and Eviction",["The Landlord may terminate this Agreement and require the Tenant to vacate at any time by giving seven days' notice without assigning any reason. The Tenant may terminate only after the end of the term.","On termination the Landlord may re-enter the premises and remove the Tenant's belongings without recourse to any court."]),
  ("Utilities",["The Tenant shall pay all electricity, gas, water and telephone bills during the tenancy."]),
  ("Dispute Resolution",["Any dispute arising from this Agreement shall be referred to a sole arbitrator appointed by the Landlord. No claim by the Tenant may be brought before any court or authority after thirty days from the date the cause of action arises."]),
  ("Governing Law",["This Agreement shall be governed by the laws of Pakistan."]),
  ("Notices",["All notices shall be in writing and delivered by hand or courier to the addresses stated above."]),
  ("Entire Agreement",["This Agreement is the entire agreement between the parties and supersedes all prior understandings. Any amendment must be in writing and signed by both parties."])],
 "Landlord: ________________ &nbsp;&nbsp;&nbsp;&nbsp; Tenant: ________________")

build("contracts/raw/sample_employment.pdf","EMPLOYMENT AGREEMENT",
 "This Employment Agreement is made on [DATE] at Karachi between [COMPANY NAME] (the 'Company') and [EMPLOYEE NAME] (the 'Employee').",
 [("Position and Duties",["The Employee is appointed as Senior Software Engineer and shall perform such duties as the Company may assign from time to time."]),
  ("Remuneration",["The Employee shall receive a monthly gross salary of PKR 350,000, payable at the end of each month.","The Company may revise or withdraw any allowance or benefit at its sole discretion without notice."]),
  ("Probation",["The first six months shall be a probationary period. During probation either party may end the employment at any time."]),
  ("Confidentiality",["The Employee shall keep confidential all non-public information of the Company during and after employment and shall not disclose it to any third party except as required by law."]),
  ("Intellectual Property",["All inventions, software and works created by the Employee in the course of employment shall be owned exclusively by the Company."]),
  ("Non-Compete",["For five years after the end of employment, anywhere in Pakistan, the Employee shall not work for, advise or hold any interest in any business that is competitive with any business of the Company or its affiliates."]),
  ("Early Exit Compensation",["If the Employee resigns or leaves within three years of the joining date, the Employee shall pay the Company PKR 5,000,000 as liquidated damages, regardless of the actual loss suffered by the Company."]),
  ("Termination",["The Company may terminate this Agreement at any time without notice and without giving any reason. The Employee must give ninety days' written notice to resign."]),
  ("Amendment",["The Company may amend any term of this Agreement at any time by notifying the Employee, and the Employee's continued service shall be deemed acceptance."]),
  ("Dispute Resolution",["Any dispute shall be finally settled by arbitration in London under rules chosen by the Company, and the Employee waives the right to approach any court in Pakistan."]),
  ("Governing Law",["This Agreement shall be governed by the laws of England."]),
  ("Severability",["If any provision is held invalid, the remaining provisions shall continue in force."])],
 "For the Company: ________________ &nbsp;&nbsp;&nbsp;&nbsp; Employee: ________________")

build("contracts/raw/sample_supply.pdf","SUPPLY AGREEMENT",
 "This Supply Agreement is made on [DATE] at Islamabad between [BUYER NAME] (the 'Buyer') and [SUPPLIER NAME] (the 'Supplier'). The Supplier shall supply industrial packaging materials to the Buyer on the terms below.",
 [("Supply and Delivery",["The Supplier shall deliver the goods listed in Schedule A to the Buyer's warehouse within ten days of each purchase order. Time is of the essence."]),
  ("Price and Payment",["The Buyer shall pay each invoice within ninety days of receipt. The Buyer may set off any amount it claims against any sum due to the Supplier."]),
  ("Quality and Inspection",["The Buyer may reject any goods within sixty days of delivery. The Supplier warrants that the goods are free from defects and fit for the purpose communicated by the Buyer."]),
  ("Indemnity",["The Supplier shall indemnify and hold harmless the Buyer from all claims, losses, damages, liabilities and expenses of any kind arising out of or connected with this Agreement. The Buyer shall have no liability to the Supplier of any kind."]),
  ("Limitation of Liability",["In no event shall the Buyer be liable for any indirect or consequential damages. The Supplier's liability shall be unlimited."]),
  ("Exclusivity",["During the term and for three years after, the Supplier shall not supply the same or similar goods to any other customer in Pakistan."]),
  ("Term and Renewal",["This Agreement shall run for three years and shall renew automatically for successive three-year periods unless the Supplier gives notice of non-renewal not less than twelve months before the end of the then current term."]),
  ("Termination",["The Buyer may terminate this Agreement at any time on seven days' notice. The Supplier may terminate only for the Buyer's uncured material breach after ninety days' notice."]),
  ("Force Majeure",["Neither party shall be liable for delay caused by events beyond its reasonable control, including flood, earthquake, strike or war, provided it notifies the other party promptly."]),
  ("Limitation Period",["Any claim by the Supplier arising from this Agreement must be commenced within three months of the cause of action, failing which it shall be barred."]),
  ("Confidentiality",["Each party shall keep the other's confidential information secret and use it only for the purposes of this Agreement."]),
  ("Governing Law and Jurisdiction",["This Agreement shall be governed by the laws of Pakistan and the courts at Islamabad shall have jurisdiction."])],
 "Buyer: ________________ &nbsp;&nbsp;&nbsp;&nbsp; Supplier: ________________")
print("ok")
