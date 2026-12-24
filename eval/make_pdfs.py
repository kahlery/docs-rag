"""Write the two PDF files of the sample corpus: python eval/make_pdfs.py

The output is committed. This is a minimal PDF writer for plain text, not a general one.
"""

import textwrap
from pathlib import Path

LABEL = "Fictional sample document. Quillhaven Instruments and its products do not exist."

WARRANTY = [
    [
        "Limited warranty for Tern and Perch",
        LABEL,
        "Quillhaven Instruments guarantees that its hardware is free of defects in material and "
        "workmanship. The warranty lasts 36 months for Tern sensors and 24 months for the Perch "
        "gateway. It starts on the day of delivery and not on the day of installation.",
        "If a device fails during this time, we repair it or replace it with an equivalent "
        "device. The replacement is covered for the rest of the original period, but for at "
        "least six months.",
    ],
    [
        "What is not covered",
        "The warranty does not cover damage caused by lightning, by flooding beyond the stated "
        "protection class, by opening the enclosure of a Tern 3, or by cleaning agents that "
        "contain chlorine. Normal ageing of batteries is not a defect. A battery that falls "
        "below half of its stated life counts as defective.",
        "The warranty ends when the serial number has been removed or made illegible.",
    ],
    [
        "Making a claim",
        "Write to support with the serial number and a photo of the device. You receive a return "
        "label within two working days. We pay for shipping both ways if the claim is accepted. "
        "If we find no fault, we charge an inspection fee of 30 euros.",
        "Enterprise customers receive the replacement in advance and have 21 days to send back "
        "the faulty device.",
        "The warranty can be transferred to a new owner once. Tell support the serial number and "
        "the name of the new owner.",
    ],
]

SAFETY = [
    [
        "Safety information for Tern 3",
        LABEL,
        "Tern 3 contains a lithium thionyl chloride cell of size C. Do not open, crush or "
        "recharge the device, and do not heat it above 85 degrees Celsius. A damaged cell can "
        "release irritating gas. Leave the room, air it for at least 30 minutes and do not touch "
        "leaked liquid without nitrile gloves.",
        "In case of fire use a class D extinguisher or dry sand. Never use water.",
    ],
    [
        "Transport and storage",
        "Sensors are shipped as dangerous goods of class 9 under UN 3091. A parcel may contain "
        "at most twelve sensors when it travels by air. Store unused sensors between 5 and 30 "
        "degrees Celsius. A sensor loses about one percent of its charge per year in storage.",
        "Disposal",
        "Do not put the sensor in household waste. Return it to Quillhaven free of charge or "
        "take it to a collection point for batteries. We recover about 70 percent of the "
        "material.",
    ],
]


def write_pdf(path: Path, pages: list[list[str]]) -> None:
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", ""]
    objects.append("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    for paragraphs in pages:
        lines = [line for p in paragraphs for line in [*textwrap.wrap(p, 85), ""]]
        shown = "\n".join(f"({_escape(line)}) Tj T*" for line in lines)
        stream = f"BT /F1 11 Tf 15 TL 60 780 Td\n{shown}\nET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        page_ids.append(len(objects) + 1)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {len(objects)} 0 R"
            " /Resources << /Font << /F1 3 0 R >> >> >>"
        )
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>"

    body, offsets = "%PDF-1.4\n", []
    for number, content in enumerate(objects, start=1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n"
    table = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF\n"
    )
    body += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}{trailer}"
    path.write_bytes(body.encode("ascii"))


def _escape(line: str) -> str:
    return line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


if __name__ == "__main__":
    target = Path(__file__).parent / "corpus" / "product"
    write_pdf(target / "warranty.pdf", WARRANTY)
    write_pdf(target / "tern-3-safety.pdf", SAFETY)
