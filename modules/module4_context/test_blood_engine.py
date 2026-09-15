import asyncio
from modules.module4_context.blood_engine import confirm_blood_markers

async def main():
    # Patient blood matching Cellulitis's expected elevated WBC/CRP
    cellulitis_blood = {"wbc": 13500, "crp": 4.2}
    print("=== Cellulitis (numeric range match) ===")
    print(await confirm_blood_markers("Cellulitis", cellulitis_blood))

    print()
    # Patient blood for a Tinea case — should show "supporting" if values
    # look unremarkable, since Tinea expects blood to be entirely normal
    tinea_blood = {"wbc": 7000, "crp": 0.3}
    print("=== Tinea ('status: normal' disease) ===")
    print(await confirm_blood_markers("Tinea", tinea_blood))

asyncio.run(main())

