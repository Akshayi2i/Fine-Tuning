# Coverage-code meanings — DRAFT for expert review (line: `gl`)

> **THESE ARE AI-GENERATED DRAFTS. DO NOT SHIP WITHOUT A COVERAGE EXPERT'S REVIEW.**
>
> Written 2026-11-30 by Claude from each code's `shown_today` / `printed_as` in
> `configs/coverage_code_meanings.yaml` plus general commercial-lines knowledge. Nothing here
> has been verified against the client's schema or an authority. The review's rule (P2) is
> explicit: meanings must be written/approved by someone who knows the coverages.
>
> **What a `meaning` is for:** the model is shown this short neutral sentence *instead of* one
> carrier's printed name, so it picks a code by what the coverage *is*, not by copying a name.
> **`tell_apart`** (optional): how to distinguish a look-alike code; filled only where codes
> are easily confused.
>
> **How to review:** check each DRAFT meaning/tell_apart; edit in place; mark the `OK?` column
> `y` (good), `edit` (you changed it), or `?` (unsure/ask). When done, I'll transfer the
> approved rows into `configs/coverage_code_meanings.yaml` (the wiring already falls back to the
> printed name while a meaning is blank, so nothing breaks until then).
>
> Scope: this is `gl` only (87 codes), the first trained line, as a sample. `wc` (3), `bopgl`
> (127), `boppr` (130) and the shared `X_` codes follow once the format and quality are agreed.

| Code | Shows today (reference) | DRAFT meaning | DRAFT tell_apart | OK? |
| --- | --- | --- | --- | --- |
| GL_BI_PD | Coverage A – BI & PD liability | Coverage A: pays damages the insured is legally liable to pay for third-party bodily injury or property damage caused by a covered occurrence. | Coverage A (BI/PD); Coverage B personal & advertising injury is GL_PERSONAL_ADVERTISING_INJURY. |  |
| GL_PRODUCTS_COMPLETED_OPS | Products-completed operations aggregate | The separate aggregate limit for BI/PD arising from the insured's products or completed work, away from its premises. | A Coverage-A aggregate tracked apart from the General Aggregate. |  |
| GL_PERSONAL_ADVERTISING_INJURY | Coverage B – personal & advertising injury | Coverage B: liability for offenses such as libel, slander, false arrest, wrongful eviction, and advertising infringement. | Coverage B; the BI/PD Coverage A is GL_BI_PD. |  |
| GL_DAMAGE_TO_PREMISES_RENTED | Damage to premises rented to you / fire legal | Liability for fire (sometimes other perils) damage to premises the insured rents or temporarily occupies. | Fire/rented-premises specific; a tenant's broader liability for the rented premises is GL_TENANTS_LEGAL_LIABILITY. |  |
| GL_LIQUOR_LIABILITY | Liquor liability | Liability arising from selling, serving, or furnishing alcoholic beverages (dram-shop exposure). |  |  |
| GL_ABUSE_MOLESTATION | Abuse or molestation liability | Liability for actual or alleged abuse or molestation by the insured or its employees. |  |  |
| GL_PROFESSIONAL_LIABILITY | Professional liability on the GL | Liability for injury or damage from rendering, or failing to render, professional services, written on the GL policy. | Professional-services errors; general BI/PD is GL_BI_PD. |  |
| GL_CARE_CUSTODY_CONTROL | Care, custody or control (limited) | Limited coverage for damage to others' property in the insured's care, custody, or control, which the standard GL excludes. |  |  |
| GL_EMPLOYEE_BENEFITS_LIABILITY | Employee benefits liability | Liability for errors or omissions in administering the insured's employee benefit programs. | Benefits-administration E&O; employment-practices claims are GL_EPL. |  |
| GL_POLLUTION_LIABILITY | Pollution liability on the GL | Liability for BI, PD, or cleanup from pollutants, written on the GL policy. | General GL pollution; contractor operations pollution is GL_CONTRACTORS_POLLUTION_LIABILITY; first-party cleanup is GL_POLLUTANT_CLEANUP. |  |
| GL_COVERAGE_EXTENSION | CGL extension / broadening endorsement | A broadening endorsement that adds or enhances several GL coverages at once. | Liability broadening; the property broadening endorsement is GL_PROPERTY_ENHANCEMENT. |  |
| GL_SNOW_PLOW_OPERATIONS | Snow plow / removal operations | Liability coverage for the insured's snow plowing or snow removal operations. |  |  |
| GL_SUPPLEMENTARY_PAYMENTS | Supplementary payments – Cov A & B | Amounts paid in addition to the limits — defense costs, bail bonds, the insured's lost earnings assisting the defense — under Coverages A and B. |  |  |
| GL_OWNERS_CONTRACTORS_PROTECTIVE | Owners & contractors protective (OCP) | A separate coverage part protecting a project owner/contractor against liability from operations performed for them by others. |  |  |
| GL_ACCOUNTS_RECEIVABLE | Accounts receivable | Property coverage for sums owed to the insured when receivable records are damaged or destroyed. |  |  |
| GL_APPURTENANT_STRUCTURES | Garages, storage & appurtenant structures | Property coverage for garages, storage buildings, and other structures appurtenant to the premises. |  |  |
| GL_ARSON_REWARD | Arson & theft reward | Reimbursement of a reward paid for information leading to an arson or theft conviction. |  |  |
| GL_AUTOMOBILE_LIABILITY | Automobile liability (CSL) | Automobile liability written on a combined single limit. | The insured's auto liability; liability for customers' autos in care is GL_GARAGEKEEPERS_LIABILITY. |  |
| GL_BI_DEPENDENT_PROPERTIES | BI from dependent properties | Business income lost from damage to a dependent (contingent) property the insured relies on, such as a key supplier or customer. | Loss at a dependent property; the insured's own off-premises operations is GL_BI_OFF_PREMISES_OPERATIONS. |  |
| GL_BI_OFF_PREMISES_OPERATIONS | BI from off-premises operations | Business income lost from the insured's operations conducted away from the described premises. |  |  |
| GL_BI_UTILITY_SERVICES | BI for off-premises utility services | Business income lost from an interruption of off-premises utility services (power, water, communications). |  |  |
| GL_BI_WEBSITES | BI from websites | Business income lost from an interruption affecting the insured's websites. |  |  |
| GL_BRANDS_LABELS | Brands & labels | Expense to relabel or remove the insured's brand from salvaged goods after a loss. |  |  |
| GL_BUILDING_PROPERTY_OF_OTHERS | Building property of others | Coverage for building property owned by others but in the insured's care or custody. |  |  |
| GL_BUSINESS_INCOME_EXTRA_EXPENSE | Business income & extra expense | Lost earnings plus the extra costs to keep operating after a covered loss. | Combined BI + extra expense at own premises; dependent-property BI is GL_BI_DEPENDENT_PROPERTIES. |  |
| GL_CIVIL_AUTHORITY | BI for civil authority orders | Business income lost when a civil authority prohibits access to the premises because of damage to nearby property. |  |  |
| GL_CLAIM_EXPENSE | Claim expense | Expenses the insured incurs in preparing or handling a covered claim. |  |  |
| GL_COLLAPSE | Collapse | Property coverage for abrupt collapse of a building or part of it from specified causes. |  |  |
| GL_COMPUTERS_WORLDWIDE | Computers worldwide | Property coverage for the insured's computer equipment on a worldwide basis. |  |  |
| GL_COMPUTER_COVERAGE | Computer coverage | Property coverage for the insured's computer equipment and media. | Equipment/media; interruption of computer operations is GL_COMPUTER_INTERRUPTION. |  |
| GL_COMPUTER_INTERRUPTION | Interruption of computer operations | Business income lost from an interruption of the insured's computer operations. |  |  |
| GL_CONDO_COVERED_PROPERTY | Condo covered property | Property coverage for a condominium association's or unit owner's covered property. |  |  |
| GL_CONTRACTORS_EQUIPMENT | Scheduled contractor's equipment | Scheduled coverage for the insured contractor's tools and equipment. | Scheduled equipment; a broader contractors inland marine endorsement is GL_CONTRACTORS_INLAND_MARINE. |  |
| GL_CONTRACTORS_POLLUTION_LIABILITY | Contractor's pollution liability | Liability for pollution conditions arising from the insured contractor's operations. | Contractor operations; general GL pollution is GL_POLLUTION_LIABILITY. |  |
| GL_CONTRACTOR_BROADENING | Contractor broadening endorsement | A broadening endorsement adding several coverages tailored to contractors. |  |  |
| GL_CONTRACT_PENALTIES | Contract penalties | Coverage for contractual penalties the insured incurs for delay or non-performance after a covered loss. |  |  |
| GL_CYBER_VIRUS_MALWARE | Cyber virus & malware | Coverage for loss caused by a computer virus or malware. |  |  |
| GL_DATA_BREACH_DEFENSE | Data breach defense & liability | Defense and liability coverage for third-party claims arising from a data breach. | Third-party defense/liability; first-party response costs are GL_DATA_BREACH_RESPONSE. |  |
| GL_DATA_BREACH_RESPONSE | Data breach response expenses | First-party expenses to respond to a data breach (notification, credit monitoring, etc.). | Response expenses; defense/liability is GL_DATA_BREACH_DEFENSE. |  |
| GL_DEBRIS_REMOVAL | Debris removal | Expense to remove debris of covered property after a covered loss. |  |  |
| GL_DETACHED_TRAILERS | Non-owned detached trailers | Liability for non-owned trailers detached from a motor vehicle while in the insured's possession. |  |  |
| GL_ELECTRONIC_DATA | Electronic data | Coverage for loss of or damage to the insured's electronic data. |  |  |
| GL_EMPLOYEE_DISHONESTY | Employee dishonesty | Coverage for loss of money, securities, or property from dishonest acts of employees. |  |  |
| GL_EPL | Employment practices liability | Claims by employees for wrongful acts such as discrimination, harassment, or wrongful termination. | Employment-practices claims; benefits-administration E&O is GL_EMPLOYEE_BENEFITS_LIABILITY. |  |
| GL_EQUIPMENT_BREAKDOWN | Equipment breakdown | Coverage for sudden mechanical or electrical breakdown of equipment (boiler & machinery). |  |  |
| GL_EXTORTION_THREATS | Extortion threats | Coverage for loss from threats of extortion against the insured. |  |  |
| GL_FINE_ARTS | Fine arts | Property coverage for fine arts owned by or in the care of the insured. |  |  |
| GL_FIRE_DEPARTMENT_SERVICE_CHARGE | Fire department service charge | Reimbursement of fire department service charges incurred responding to a covered loss. |  |  |
| GL_FIRE_EXTINGUISHER_RECHARGE | Fire extinguisher recharge | Expense to recharge or replace fire-extinguishing equipment after a covered loss. |  |  |
| GL_FORGERY | Forgery (cards, currency, money orders) | Coverage for loss from forgery or alteration of the insured's instruments, including credit cards, currency, and money orders. |  |  |
| GL_FRAUDULENT_TRANSFER | Fraudulent transfer | Coverage for loss from being fraudulently induced to transfer money or property (e.g. social-engineering fraud). |  |  |
| GL_GLASS_EXPENSE | Glass expense | Coverage for expenses to repair or replace covered glass. |  |  |
| GL_IDENTITY_RECOVERY | Identity recovery | Expense coverage helping the insured (or employees) recover from identity theft. |  |  |
| GL_INSTALLATION_FLOATER | Installation floater | Inland marine coverage for materials and equipment during installation at a job site. |  |  |
| GL_LEASEHOLD_IMPROVEMENTS | Leasehold improvements | Coverage for the insured tenant's improvements and betterments to leased premises. |  |  |
| GL_LEASE_ASSESSMENT | Lease assessment | Coverage for assessments charged to the insured under a lease after a covered loss. |  |  |
| GL_LOCK_KEY | Lock & key replacement | Expense to replace locks and keys after a covered loss. | Replacement after a loss; expense arising specifically from lost keys is GL_LOST_KEYS. |  |
| GL_LOST_KEYS | Lost keys | Expense arising from lost keys. | Lost-key expense; post-loss lock/key replacement is GL_LOCK_KEY. |  |
| GL_MONEY_SECURITIES | Money & securities | Coverage for loss of money and securities by theft, disappearance, or destruction. |  |  |
| GL_NEWLY_ACQUIRED_PROPERTY | Newly acquired / constructed property | Automatic coverage for property newly acquired or constructed, for a limited time and amount. |  |  |
| GL_ORDINANCE_OR_LAW | Ordinance or law | Added cost to rebuild to current building codes after a covered loss (demolition, increased cost of construction). |  |  |
| GL_OUTDOOR_PROPERTY | Outdoor property | Property coverage for outdoor property such as trees, shrubs, plants, and fences. | Trees/shrubs/fences; signs are GL_OUTDOOR_SIGNS; paved surfaces are GL_PAVED_SURFACES. |  |
| GL_OUTDOOR_SIGNS | Outdoor signs on premises | Coverage for outdoor signs at the insured premises. |  |  |
| GL_PAIRS_OR_SETS | Pairs or sets | The basis for valuing a loss to one article of a pair or set. |  |  |
| GL_PAVED_SURFACES | Paved surfaces | Property coverage for paved surfaces such as parking lots and walkways. |  |  |
| GL_PERSONAL_EFFECTS | Personal effects | Coverage for personal effects of the insured or employees at the premises. |  |  |
| GL_POLLUTANT_CLEANUP | Pollutants clean up & removal | First-party expense to clean up and remove pollutants from the insured's land or water after a covered loss. | First-party cleanup of own site; third-party pollution liability is GL_POLLUTION_LIABILITY. |  |
| GL_PRESERVATION_OF_PROPERTY | Preservation of property | Coverage for property while removed to preserve it from a covered loss. |  |  |
| GL_PROPERTY_OFF_PREMISES | Property off-premises | Coverage for covered property temporarily away from the described premises. | General off-premises property; business personal property off premises is GL_BPP_OFF_PREMISES. |  |
| GL_SALESPERSONS_SAMPLES | Salespersons samples | Coverage for samples carried by the insured's salespersons. |  |  |
| GL_SPOILAGE | Spoilage (perishables, refrigeration) | Coverage for spoilage of perishable goods, including refrigeration breakdown or contamination. |  |  |
| GL_SUMP_BACKUP | Sump overflow, sewer & drain back-up | Coverage for damage from sump overflow or sewer and drain back-up. |  |  |
| GL_TENANTS_LEGAL_LIABILITY | Tenant's legal liability | The insured tenant's liability for damage to the rented premises. | Broad tenant liability; fire-specific damage to rented premises is GL_DAMAGE_TO_PREMISES_RENTED. |  |
| GL_THEFT_DAMAGE_TO_BUILDING | Theft damage to building | Coverage for damage to the building caused by theft or attempted theft. |  |  |
| GL_TRANSIT | Transit coverage | Coverage for covered property while in transit. | Property in transit; business income during transit is GL_TRANSIT_BUSINESS_INCOME. |  |
| GL_TRANSIT_BUSINESS_INCOME | Transit business income | Business income lost from a covered loss to property in transit. |  |  |
| GL_UMBRELLA_LIABILITY | Umbrella liability | Excess liability sitting above the underlying GL (and other) limits, written with the package. | Excess/umbrella; primary BI/PD is GL_BI_PD. |  |
| GL_UNAUTHORIZED_CARD_USE | Unauthorized business card use | Coverage for loss from unauthorized use of the insured's business cards. |  |  |
| GL_VALUABLE_PAPERS | Valuable papers & records | Coverage for loss to valuable papers and records. |  |  |
| GL_WATER_DAMAGE_OTHER_LIQUID | Water / other liquid, powder, molten damage | Coverage for damage from water or another liquid, powder, or molten material escaping equipment or systems. |  |  |
| GL_BUILDING | Building (package property part) | The building (structure) property part of a package policy. | The structure; contents are GL_BUSINESS_PERSONAL_PROPERTY. |  |
| GL_BUSINESS_PERSONAL_PROPERTY | Business personal property (package part) | The business personal property (contents) part of a package policy. | Contents at premises; the building is GL_BUILDING; off-premises contents are GL_BPP_OFF_PREMISES. |  |
| GL_BPP_OFF_PREMISES | Business personal property – off premises | Business personal property while away from the described premises. | Contents off premises; at-premises contents are GL_BUSINESS_PERSONAL_PROPERTY. |  |
| GL_LOSS_OF_INCOME | Loss of income (package property part) | The loss-of-income (business income) property part of a package policy. |  |  |
| GL_CONTRACTORS_INLAND_MARINE | Contractors inland marine endorsement | An enhanced inland marine endorsement for contractors (tools, equipment, installation). |  |  |
| GL_PROPERTY_ENHANCEMENT | Property enhancement endorsement | A property broadening endorsement adding or increasing several property coverages. | Property broadening; the liability broadening endorsement is GL_COVERAGE_EXTENSION. |  |
| GL_GARAGEKEEPERS_LIABILITY | Garagekeepers liability | Liability for damage to customers' vehicles left in the insured's care (garage/auto-service risks). | Customers' autos in care; the insured's own auto liability is GL_AUTOMOBILE_LIABILITY. |  |
