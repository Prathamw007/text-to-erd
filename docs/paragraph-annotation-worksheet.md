# Paragraph-Level Human Annotation & Verification Worksheet

**Date:** 2026-12-05  
**Important Rules:**
- Every prepopulated row is marked `MODEL_PROPOSED` and is **never** treated as human-verified automatically.
- All `71` `UNSUPPORTED` candidates from triage are excluded.
- Cardinality options: `1:1`, `1:N`, `N:1`, `M:N`, `UNKNOWN`, `NO_RELATION`.
- To approve a paragraph for export, set `Fully reviewed: YES` and `Annotation complete: YES`.
- Candidate-level review choices are in `data/annotation/external_review/*_candidates_review.csv`.

---

## Part A: ER2Text Paragraphs (12 Unique Documents)

### Document `er2text_test01`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test1/description.txt`)
- **Reference ER Model:** `test_cases/test1/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test01`

**Original Paragraph:**
> You are requested to create a database for management of a platform providing multimedia contents. Describe the Entity-Relationship diagram addressing the following specifications.
Platform users are identified by a unique code and characterized by nickname, email address, and their facebook page (if available). For users who financially support the platform, the sponsorship fee paid by the user is available.
The multimedia contents available through the platform are pictures, videos, and audios. Multimedia contents are provided by platform users. Each multimedia content is identified by means of a numeric code and by the user who provided that content. Each multimedia content is also characterized by a name, a short textual description, and a list of keyworks. Additional information is available for each content type. Specifically, for audios the duration in minutes is available, for photos the format (e.g., png or jpeg) is given, and for videos both the duration in minutes and the resolution are known.
The database must record when each user connected to the platform. Specifically, for each user, the database must record the dates when the user was connected to the platform and the total number of minutes the user was connected to the platform on each date.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| USER | users | MODEL_PROPOSED (aligned) | |
| MULTIMEDIA_CONTENT | multimedia contents | MODEL_PROPOSED (aligned) | |
| AUDIO | audios | MODEL_PROPOSED (aligned) | |
| PICTURE | pictures | MODEL_PROPOSED (aligned) | |
| VIDEO | videos | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| UCode | USER | unique code | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Nickname | USER | nickname | MODEL_PROPOSED (aligned) | |
| Email | USER | email | MODEL_PROPOSED (aligned) | |
| Facebook_page | USER | facebook page | MODEL_PROPOSED (aligned) | |
| Sponsorship_fee | SUPPORTER | sponsorship fee | MODEL_PROPOSED (aligned) | |
| MCCode | MULTIMEDIA_CONTENT | numeric code | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Name | MULTIMEDIA_CONTENT | name | MODEL_PROPOSED (aligned) | |
| Description | MULTIMEDIA_CONTENT | description | MODEL_PROPOSED (aligned) | |
| Keywords | MULTIMEDIA_CONTENT | list of keyworks | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Duration | AUDIO | duration | MODEL_PROPOSED (aligned) | |
| Format | PICTURE | format | MODEL_PROPOSED (aligned) | |
| Duration | VIDEO | duration | MODEL_PROPOSED (aligned) | |
| Resolution | VIDEO | resolution | MODEL_PROPOSED (aligned) | |
| Date | TIME | dates | MODEL_PROPOSED (aligned) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| USER | UCode | Existing | MODEL_PROPOSED (ER_model id) | |
| MULTIMEDIA_CONTENT | MCCode | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME | Date | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**`NEEDS_HUMAN_REVIEW` Candidates for This Document:**
- `[M1 ENTITY]` `SUPPORTER` (owner: `None`) -> proposed `users who financially support the platform` (`Relative-clause subtype description.`)
- `[M2 REL]` `er2text_test01_rel01`: `MULTIMEDIA_CONTENT` -> `USER` proposed `N:1` (orig `1:N`) | [E1]Multimedia contents[/E1] are provided by platform [E2]users[/E2].

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

### Document `er2text_test02`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test2/description.txt`)
- **Reference ER Model:** `test_cases/test2/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test02`

**Original Paragraph:**
> We want to create the database for the consultation of historical books in a museum by some scholars. To consult the books each person must register at the museum and acquire a card. Persons are identified by the identification code of the card; you also know the name, surname, a telephone number, an e-mail address, and the address of the facebook page (if available). 
The books available at the museum are characterized by the ISBN, the title and the list of co-authors of the book. For each book the list of titles of the chapters of the book is also known. If the book is part of a series, you also know the name of the series and the number that characterizes the book within the series. Each author is identified by a unique code and characterized by the name, surname and any eventual pseudonym used to write.
Each consultation of a book is characterized by the person who made it, the date on which it was made, the required book, and the state of wear of the book when withdrawn by the person for consultation. Consider that the same book can be consulted by at most one person on each day. Consider also that the same person can consult several different books in the same day and can consult the same book several times but on different dates.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| PERSON | person | MODEL_PROPOSED (aligned) | |
| CONSULTATION | consultation | MODEL_PROPOSED (aligned) | |
| BOOK | books | MODEL_PROPOSED (aligned) | |
| AUTHOR | authors | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| Num_card | PERSON | identification code of the card | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Name | PERSON | name | MODEL_PROPOSED (aligned) | |
| Surname | PERSON | surname | MODEL_PROPOSED (aligned) | |
| Phone | PERSON | telephone number | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Facebook_page | PERSON | facebook page | MODEL_PROPOSED (aligned) | |
| Email | PERSON | e-mail address | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Date | CONSULTATION | date | MODEL_PROPOSED (aligned) | |
| Wear | CONSULTATION | wear | MODEL_PROPOSED (aligned) | |
| Title | BOOK | title | MODEL_PROPOSED (aligned) | |
| ISBN | BOOK | ISBN | MODEL_PROPOSED (aligned) | |
| Chapters | BOOK | chapters | MODEL_PROPOSED (aligned) | |
| SeriesName | SERIES_BOOK | name of the series | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Name | AUTHOR | name | MODEL_PROPOSED (aligned) | |
| CodA | AUTHOR | unique code | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Surname | AUTHOR | surname | MODEL_PROPOSED (aligned) | |
| Pseudonym | AUTHOR | pseudonym | MODEL_PROPOSED (aligned) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| CONSULTATION | PERFORM | PERSON | N:1 | Each consultation of a book is characterized by the person who made it, the date on which it was made, the required book, and the state of wear of the book when withdrawn by the person for consultation. | MODEL_PROPOSED (STRONG_EVIDENCE) |
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| PERSON | Num_card | Existing | MODEL_PROPOSED (ER_model id) | |
| CONSULTATION | Date | Existing | MODEL_PROPOSED (ER_model id) | |
| BOOK | ISBN | Existing | MODEL_PROPOSED (ER_model id) | |
| AUTHOR | CodA | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**`NEEDS_HUMAN_REVIEW` Candidates for This Document:**
- `[M1 ATTRIBUTE]` `BookNumber` (owner: `SERIES_BOOK`) -> proposed `number that characterizes the book within the series` (`Long descriptive span.`)
- `[M2 REL]` `er2text_test02_rel02`: `CONSULTATION` -> `BOOK` proposed `N:1` (orig `1:N`) | We want to create the database for the [E1]consultation[/E1] of historical [E2]books[/E2] in a museum by some scholars.
- `[M2 REL]` `er2text_test02_rel03`: `BOOK` -> `AUTHOR` proposed `M:N` (orig `M:N`) | The [E1]books[/E1] available at the museum are characterized by the ISBN, the title and the list of co-[E2]authors[/E2] of the book.

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

### Document `er2text_test03`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test3/description.txt`)
- **Reference ER Model:** `test_cases/test3/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test03`

**Original Paragraph:**
> We want to create the database for the management of boat rental at a sports club. To rent a boat you  need to become a member of the sports club by signing a membership card.  The members of the club are characterized by the number of the membership card, the name, the surname, a telephone number, and the number of the nautical license (if available). 
Each boat is identified by a unique numerical code and is characterized by the name of the manufacturer and the year of construction.  For boats that have cabins, the list of optionals mounted on board (such as GPS, fridge, shower, oven, etc.) are known.  Each manufacturer is identified by a unique code and is characterized by the name and address of the registered office.You want to keep track of the boat rentals made by members. Each rental is characterized by the rented boat, the date on which the rental was made, the partner who made the rental and the rental cost.  Consider that a boat can be rented by at most one member on each day. Also consider that the same member can rent several different boats on the same day, and can rent the same boat several times but on different dates.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| MEMBER | member | MODEL_PROPOSED (aligned) | |
| RENTAL | rental | MODEL_PROPOSED (aligned) | |
| BOAT | boat | MODEL_PROPOSED (aligned) | |
| MANUFACTURER | manufacturer | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| Num_card | MEMBER | number of the membership card | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Name | MEMBER | name | MODEL_PROPOSED (aligned) | |
| Surname | MEMBER | surname | MODEL_PROPOSED (aligned) | |
| Phone | MEMBER | telephone number | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Licence | MEMBER | number of the nautical license | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Date | RENTAL | date | MODEL_PROPOSED (aligned) | |
| Cost | RENTAL | cost | MODEL_PROPOSED (aligned) | |
| ConstructionYear | BOAT | year of construction | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| CodB | BOAT | unique numerical code | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| optionals | WITH_CABIN | optionals | MODEL_PROPOSED (aligned) | |
| MName | MANUFACTURER | name of the manufacturer | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Address | MANUFACTURER | address | MODEL_PROPOSED (aligned) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| BOAT | PRODUCED | MANUFACTURER | N:1 | Each boat is identified by a unique numerical code and is characterized by the name of the manufacturer and the year of construction. | MODEL_PROPOSED (STRONG_EVIDENCE) |
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| MEMBER | Num_card | Existing | MODEL_PROPOSED (ER_model id) | |
| RENTAL | Date | Existing | MODEL_PROPOSED (ER_model id) | |
| BOAT | CodB | Existing | MODEL_PROPOSED (ER_model id) | |
| MANUFACTURER | CodM | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**`NEEDS_HUMAN_REVIEW` Candidates for This Document:**
- `[M1 ENTITY]` `WITH_CABIN` (owner: `None`) -> proposed `boats that have cabins` (`Descriptive subtype phrase.`)
- `[M2 REL]` `er2text_test03_rel01`: `RENTAL` -> `MEMBER` proposed `N:1` (orig `1:N`) | You want to keep track of the boat [E1]rentals[/E1] made by [E2]members[/E2].
- `[M2 REL]` `er2text_test03_rel02`: `BOAT` -> `RENTAL` proposed `1:N` (orig `N:1`) | We want to create the database for the management of [E1]boat[/E1] [E2]rental[/E2] at a sports club.

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

### Document `er2text_test04`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test4/description.txt`)
- **Reference ER Model:** `test_cases/test4/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test04`

**Original Paragraph:**
> You are requested to design the database of a medical screening center that performs radiology examinations. 
Staff working at the radiology department are identified by a unique code and they are characterized by name and surname. Staff can be either technicians (that take and supervise the exams), radiologists or engineers (that monitor the equipment). For technicians, the list of qualifications (if available) is known, whereas for radiologists the years of experience are known. 
Patients attending the screening center are identified by their SSN, and they are characterized by name, surname, date of birth, and phone number. 
Several scanners are available at the screening center. Each scanner is characterized by a unique identifier, the vendor, and optionally the date of the last software update. 
The database must register all exams that were performed on patients. For each exam, you are requested to store the patient who performed the exam, the exam date start and end time, the single technician who supervised the exam and the scanner on which it was executed. Additionally, the exam is characterized by its status (indicating whether the exam was complete or not) and possibly a list of symptoms reported by the patient. A patient can take multiple exams on the same date, but at different times. 
The database must also register all calibrations that were performed on each scanner. For each calibration performed on a scanner, the date, start time, end time and result are known. An engineer can calibrate multiple scanners, also on the same date. Multiple engineers may be required to perform a calibration on the same scanner, also on the same date. However, the same engineer may be required to calibrate the same scanner only once a day.
Radiologists can take refresher courses. A refresher course is identified by a unique identifier, and is associated with a title, the list of topics and the number of credits awarded. A radiologist can take multiple refresher courses, but she/he can take each course only once. For each radiologist and course, you need to register the date the course was taken and the evaluation the radiologist received at the end.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| PATIENT | Patients | MODEL_PROPOSED (aligned) | |
| EXAM | exams | MODEL_PROPOSED (aligned) | |
| SCANNER | scanners | MODEL_PROPOSED (aligned) | |
| STAFF | Staff | MODEL_PROPOSED (aligned) | |
| TECHNICIAN | technicians | MODEL_PROPOSED (aligned) | |
| RADIOLOGIST | radiologists | MODEL_PROPOSED (aligned) | |
| ENGINEER | engineers | MODEL_PROPOSED (aligned) | |
| REFRESHER_COURSE | refresher courses | MODEL_PROPOSED (aligned) | |
| TIME | time | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| SSN | PATIENT | SSN | MODEL_PROPOSED (aligned) | |
| Name | PATIENT | name | MODEL_PROPOSED (aligned) | |
| Surname | PATIENT | surname | MODEL_PROPOSED (aligned) | |
| DateOfBirth | PATIENT | date of birth | MODEL_PROPOSED (aligned) | |
| PhoneNumber | PATIENT | phone number | MODEL_PROPOSED (aligned) | |
| Date | EXAM | date | MODEL_PROPOSED (aligned) | |
| StartTime | EXAM | start time | MODEL_PROPOSED (aligned) | |
| Status | EXAM | status | MODEL_PROPOSED (aligned) | |
| SID | SCANNER | unique identifier | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Software_update | SCANNER | software update | MODEL_PROPOSED (aligned) | |
| Vendor | SCANNER | vendor | MODEL_PROPOSED (aligned) | |
| Name | STAFF | name | MODEL_PROPOSED (aligned) | |
| Surname | STAFF | surname | MODEL_PROPOSED (aligned) | |
| YearsExperience | RADIOLOGIST | years of experience | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Title | REFRESHER_COURSE | title | MODEL_PROPOSED (aligned) | |
| NumberCredits | REFRESHER_COURSE | number of credits | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Topics | REFRESHER_COURSE | topics | MODEL_PROPOSED (aligned) | |
| Date | TIME | date | MODEL_PROPOSED (aligned) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| EXAM | ON | SCANNER | N:1 | For each exam, you are requested to store the patient who performed the exam, the exam date start and end time, the single technician who supervised the exam and the scanner on which it was executed. | MODEL_PROPOSED (STRONG_EVIDENCE) |
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| PATIENT | SSN | Existing | MODEL_PROPOSED (ER_model id) | |
| EXAM | Date | Existing | MODEL_PROPOSED (ER_model id) | |
| EXAM | StartTime | Existing | MODEL_PROPOSED (ER_model id) | |
| SCANNER | SID | Existing | MODEL_PROPOSED (ER_model id) | |
| STAFF | StaffID | Existing | MODEL_PROPOSED (ER_model id) | |
| REFRESHER_COURSE | CourseID | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME | Date | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**`NEEDS_HUMAN_REVIEW` Candidates for This Document:**
- `[M1 ATTRIBUTE]` `Symptoms (optional` (owner: `EXAM`) -> proposed `symptoms` (`ER_model parser split '(optional, multi)' at comma; base noun span found in description.`)
- `[M1 ATTRIBUTE]` `StaffID` (owner: `STAFF`) -> proposed `unique identifier` (`Multiple 'unique identifier' spans in doc; needs disambiguation.`)
- `[M1 ATTRIBUTE]` `Qualifications (optional` (owner: `TECHNICIAN`) -> proposed `qualifications` (`ER_model parser split '(optional, multi)' at comma; base noun span found in description.`)
- `[M1 ATTRIBUTE]` `CourseID` (owner: `REFRESHER_COURSE`) -> proposed `unique identifier` (`Multiple 'unique identifier' spans in doc; needs disambiguation.`)
- `[M2 REL]` `er2text_test04_rel01`: `EXAM` -> `PATIENT` proposed `N:1` (orig `1:N`) | The database must register all [E1]exams[/E1] that were performed on [E2]patients[/E2].
- `[M2 REL]` `er2text_test04_rel03`: `TECHNICIAN` -> `EXAM` proposed `1:N` (orig `N:1`) | Staff can be either [E1]technicians[/E1] (that take and supervise the [E2]exams[/E2]), radiologists or engineers (that monitor the equipment).
- `[M2 REL]` `er2text_test04_rel04`: `RADIOLOGIST` -> `REFRESHER_COURSE` proposed `M:N` (orig `M:N`) | [E1]Radiologists[/E1] can take [E2]refresher courses[/E2].

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

### Document `er2text_test05`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test5/description.txt`)
- **Reference ER Model:** `test_cases/test5/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test05`

**Original Paragraph:**
> You are requested to create the database for managing a cluster of servers.
Each server  in the cluster is identified by a unique code and its brand, date of purchase, and IP address are known. Servers can be of the following types: CPU-equipped servers, GPU-equipped servers or both. For servers with CPUs, the number of CPUs and the amount of RAM available (in GB) are known. For servers with GPUs, the number of GPUs and the amount of VRAM available (in GB) are known.
Users who access the cluster are identified by their tax ID; the email address and a telephone number (if available) are known.
It is requested to track user utilization  only for servers with at least one GPU. Each period of use is described by the GPU server that was  used, the user who used it, the period of use (indicated by the start date and time, and the end date and time) and the cost of use. Consider  that each user can use the same GPU server multiple times over different periods of time,    and that multiple different users  can use the same GPU server at the same time. 
In the event of problems, users can send reports to cluster administrators. Each report is characterized by the user who sent it, a timestamp indicating the instant in which the report was sent, the   administrator who will have to manage it and a brief description. Consider that at any time (timestamp) each user can send only one report; The same administrator can handle multiple reports at the same time.
Cluster administrators  are identified by a unique code; they are described by their first name, last name, list of phone numbers, and list of permissions they have on the cluster. Each permission is identified by a unique code and is characterized by a textual description. For each administrator you want to memorize the reason for which each permission was assigned.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| ADMINISTRATOR | administrators | MODEL_PROPOSED (aligned) | |
| SERVER | servers | MODEL_PROPOSED (aligned) | |
| CPU | CPU | MODEL_PROPOSED (aligned) | |
| GPU | GPU | MODEL_PROPOSED (aligned) | |
| REPORT | reports | MODEL_PROPOSED (aligned) | |
| TIME | time | MODEL_PROPOSED (aligned) | |
| USER | Users | MODEL_PROPOSED (aligned) | |
| PERMISSION | permissions | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| Name | ADMINISTRATOR | name | MODEL_PROPOSED (aligned) | |
| Surname | ADMINISTRATOR | last name | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Phone | ADMINISTRATOR | phone | MODEL_PROPOSED (aligned) | |
| IP | SERVER | IP | MODEL_PROPOSED (aligned) | |
| PurchaseDate | SERVER | date of purchase | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| CodeS | SERVER | code | MODEL_PROPOSED (aligned) | |
| Brand | SERVER | brand | MODEL_PROPOSED (aligned) | |
| NumCPUs | CPU | number of CPUs | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| RAM | CPU | RAM | MODEL_PROPOSED (aligned) | |
| NumGPUs | GPU | number of GPUs | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| VRAM | GPU | VRAM | MODEL_PROPOSED (aligned) | |
| Timestamp | REPORT | timestamp | MODEL_PROPOSED (aligned) | |
| Description | REPORT | description | MODEL_PROPOSED (aligned) | |
| StartDate | TIME | start date | MODEL_PROPOSED (aligned) | |
| Email | USER | email | MODEL_PROPOSED (aligned) | |
| Phone | USER | phone | MODEL_PROPOSED (aligned) | |
| CodeU | USER | tax ID | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Code | PERMISSION | code | MODEL_PROPOSED (aligned) | |
| Description | PERMISSION | description | MODEL_PROPOSED (aligned) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| ADMINISTRATOR | CodeA | Existing | MODEL_PROPOSED (ER_model id) | |
| SERVER | CodeS | Existing | MODEL_PROPOSED (ER_model id) | |
| REPORT | Timestamp | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME | StartDate | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME | StartTime | Existing | MODEL_PROPOSED (ER_model id) | |
| USER | CodeU | Existing | MODEL_PROPOSED (ER_model id) | |
| PERMISSION | Code | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**`NEEDS_HUMAN_REVIEW` Candidates for This Document:**
- `[M1 ATTRIBUTE]` `CodeA` (owner: `ADMINISTRATOR`) -> proposed `unique code` (`Multiple 'unique code' spans in doc; needs disambiguation.`)
- `[M1 ATTRIBUTE]` `StartTime` (owner: `TIME`) -> proposed `start date and time` (`Combined date+time span.`)
- `[M2 REL]` `er2text_test05_rel01`: `REPORT` -> `ADMINISTRATOR` proposed `N:1` (orig `1:N`) | In the event of problems, users can send [E1]reports[/E1] to cluster [E2]administrators[/E2].
- `[M2 REL]` `er2text_test05_rel02`: `USER` -> `REPORT` proposed `1:N` (orig `N:1`) | In the event of problems, [E1]users[/E1] can send [E2]reports[/E2] to cluster administrators.
- `[M2 REL]` `er2text_test05_rel03`: `ADMINISTRATOR` -> `PERMISSION` proposed `M:N` (orig `M:N`) | Cluster [E1]administrators[/E1]  are identified by a unique code; they are described by their first name, last name, list of phone numbers, and list of [E2]permissions[/E2] they have on the cluster.

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

### Document `er2text_test07`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test7/description.txt`)
- **Reference ER Model:** `test_cases/test7/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test07`

**Original Paragraph:**
> The police need to design a database to collect information about the control of territory perfomed by its officers. Design the Entity-Relationship diagram according to the following specifications:
Police officers are characterized by a unique alphanumeric code, first name, last name, birth date, email, and list of phone numbers. 
Cities of the territory are identified by a unique code and characterized by name, size in squared km, and total population. Each city is divided into areas identified by a unique alphanumeric code within the city and described by the bounding box coordinates (i.e., topx, topy, bottomx, bottomy).
Officers monitor the areas of the territory. The database must keep track of the time periods in which each officer monitors an area. A time period is described by the start date, start time, end date (if available), and end time (if available). Each officer can monitor serval areas in the same time period, and the same area can be monitored by different officers.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| OFFICER | officers | MODEL_PROPOSED (aligned) | |
| AREA | areas | MODEL_PROPOSED (aligned) | |
| CITY | Cities | MODEL_PROPOSED (aligned) | |
| TIME | time | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| Surname | OFFICER | last name | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Name | OFFICER | name | MODEL_PROPOSED (aligned) | |
| BirthDate | OFFICER | birth date | MODEL_PROPOSED (aligned) | |
| email | OFFICER | email | MODEL_PROPOSED (aligned) | |
| Tel | OFFICER | phone numbers | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| CodC | AREA | unique alphanumeric code within the city | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| BoundingBox | AREA | bounding box | MODEL_PROPOSED (aligned) | |
| IdC | CITY | unique code | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Population | CITY | population | MODEL_PROPOSED (aligned) | |
| Name | CITY | name | MODEL_PROPOSED (aligned) | |
| StartDate | TIME | start date | MODEL_PROPOSED (aligned) | |
| StarTime | TIME | start time | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| CITY | BELONG | AREA | 1:N | Each city is divided into areas identified by a unique alphanumeric code within the city and described by the bounding box coordinates (i.e., topx, topy, bottomx, bottomy). | MODEL_PROPOSED (STRONG_EVIDENCE) |
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| OFFICER | PID | Existing | MODEL_PROPOSED (ER_model id) | |
| AREA | CodC | Existing | MODEL_PROPOSED (ER_model id) | |
| CITY | IdC | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME | StartDate | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME | StarTime | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**`NEEDS_HUMAN_REVIEW` Candidates for This Document:**
- `[M1 ATTRIBUTE]` `PID` (owner: `OFFICER`) -> proposed `unique alphanumeric code` (`Shared wording with AREA code; needs disambiguation.`)

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

### Document `er2text_test08`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test8/description.txt`)
- **Reference ER Model:** `test_cases/test8/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test08`

**Original Paragraph:**
> We want to create a database for an online newspaper publisher.
The newspapers published by the publisher are identified by a unique code, and their name and year of foundation are known.
Members of the editorial board of the newspapers are identified by their email address, and their name, surname, and a phone number (if available) are known.
For each member of the editorial board, we want to keep track of the roles held in each newspaper and the periods (start date and end date) during which they held that role. Consider that, during the same period, each member of the board can hold a role in different newspapers but cannot hold multiple roles in the same newspaper. A member of the editorial board can hold the same role multiple times for the same newspaper.
The volumes published for each newspaper are identified by a unique progressive number within the reference newspaper and are characterized by the year and month of publication and the name of the editorial board member who oversaw the publication of that volume.
Within each volume, articles are published. Each article is identified by a unique code within the reference volume and is characterized by the title, the number of pages, and the list of authors. Articles can be freely accessible or paid. For freely accessible articles, the type of access is known (for example, "Bronze," "Gold," or "Diamond"), while for paid articles, the cost to purchase the article is known.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| MEMBER | Members | MODEL_PROPOSED (aligned) | |
| TIME | times | MODEL_PROPOSED (aligned) | |
| NEWSPAPER | newspaper | MODEL_PROPOSED (aligned) | |
| VOLUME | volumes | MODEL_PROPOSED (aligned) | |
| ARTICLE | articles | MODEL_PROPOSED (aligned) | |
| PAID_ARTICLES | paid articles | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| Email | MEMBER | email | MODEL_PROPOSED (aligned) | |
| Surname | MEMBER | surname | MODEL_PROPOSED (aligned) | |
| Telephone | MEMBER | phone number | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Name | MEMBER | name | MODEL_PROPOSED (aligned) | |
| Initial_Date | TIME | start date | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Fondation_year | NEWSPAPER | year of foundation | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Year | VOLUME | year | MODEL_PROPOSED (aligned) | |
| Num_Vol | VOLUME | unique progressive number | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Month | VOLUME | month | MODEL_PROPOSED (aligned) | |
| Title | ARTICLE | title | MODEL_PROPOSED (aligned) | |
| CodA | ARTICLE | unique code within the reference volume | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Num_pages | ARTICLE | number of pages | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Authors | ARTICLE | authors | MODEL_PROPOSED (aligned) | |
| Price | PAID_ARTICLES | cost to purchase the article | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Type | FREE_ACCCESS | type | MODEL_PROPOSED (aligned) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| VOLUME | OF | NEWSPAPER | N:1 | The volumes published for each newspaper are identified by a unique progressive number within the reference newspaper and are characterized by the year and month of publication and the name of the editorial board member who oversaw the publication of that volume. | MODEL_PROPOSED (STRONG_EVIDENCE) |
| VOLUME | EDITS | MEMBER | N:1 | The volumes published for each newspaper are identified by a unique progressive number within the reference newspaper and are characterized by the year and month of publication and the name of the editorial board member who oversaw the publication of that volume. | MODEL_PROPOSED (STRONG_EVIDENCE) |
| VOLUME | IN | ARTICLE | 1:N | Within each volume, articles are published. | MODEL_PROPOSED (STRONG_EVIDENCE) |
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| MEMBER | Email | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME | Initial_Date | Existing | MODEL_PROPOSED (ER_model id) | |
| NEWSPAPER | CodN | Existing | MODEL_PROPOSED (ER_model id) | |
| ARTICLE | CodA | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**`NEEDS_HUMAN_REVIEW` Candidates for This Document:**
- `[M1 ENTITY]` `FREE_ACCCESS` (owner: `None`) -> proposed `freely accessible articles` (`Descriptive subtype phrase.`)
- `[M1 ATTRIBUTE]` `CodN` (owner: `NEWSPAPER`) -> proposed `unique code` (`Multiple 'unique code' spans in doc.`)
- `[M1 ATTRIBUTE]` `NewsPaperName` (owner: `NEWSPAPER`) -> proposed `name` (`Generic 'name' in newspaper sentence.`)

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

### Document `er2text_test09`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test9/description.txt`)
- **Reference ER Model:** `test_cases/test9/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test09`

**Original Paragraph:**
> We want to create a database for a chain of kitchen appliance stores.
The stores are identified by a unique code, and their address is known, described by street, house number, and city, along with a phone number.
The kitchen appliances are identified by a unique code, and their brand, model name, and selling price are known. For refrigerators, the volume of the freezer and refrigerator compartments is known, while for cooktops, the type (e.g., gas or induction) and the number of burners are known.
To make purchases, store customers must register with the store chain. Each customer is characterized by SSN, name, surname, and optionally an email address.
Employees at the stores are identified by their employee number, and their name, surname, and hiring date are known. We want to keep track of each employee's work shifts. Work shifts are characterized by date, start time, and end time. Each employee can work only one shift per day, and this shift is carried out at only one store.
Customers make purchases at the stores. Each purchase is characterized by the customer, the purchase timestamp, the store where it was made, and the list of appliances, along with their quantities, that were purchased. It is assumed that a customer cannot make multiple purchases at the same time.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| RETAIL_STORE | stores | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| PURCHASE | purchases | MODEL_PROPOSED (aligned) | |
| EMPLOYEE | Employees | MODEL_PROPOSED (aligned) | |
| APPLIANCE | appliance | MODEL_PROPOSED (aligned) | |
| REFRIGERATOR | refrigerators | MODEL_PROPOSED (aligned) | |
| COOKTOP | cooktops | MODEL_PROPOSED (aligned) | |
| SHIFT | shifts | MODEL_PROPOSED (aligned) | |
| CUSTOMER | customers | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| Address | RETAIL_STORE | address | MODEL_PROPOSED (aligned) | |
| Phone | RETAIL_STORE | phone | MODEL_PROPOSED (aligned) | |
| Timestamp | PURCHASE | timestamp | MODEL_PROPOSED (aligned) | |
| CodeE | EMPLOYEE | employee number | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Name | EMPLOYEE | name | MODEL_PROPOSED (aligned) | |
| Surname | EMPLOYEE | surname | MODEL_PROPOSED (aligned) | |
| HiringDate | EMPLOYEE | hiring date | MODEL_PROPOSED (aligned) | |
| Model | APPLIANCE | model | MODEL_PROPOSED (aligned) | |
| Brand | APPLIANCE | brand | MODEL_PROPOSED (aligned) | |
| SellingPrice | APPLIANCE | selling price | MODEL_PROPOSED (aligned) | |
| NumberBurners | COOKTOP | number of burners | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Date | SHIFT | date | MODEL_PROPOSED (aligned) | |
| StartTime | SHIFT | start time | MODEL_PROPOSED (aligned) | |
| EndTime | SHIFT | end time | MODEL_PROPOSED (aligned) | |
| Email | CUSTOMER | email | MODEL_PROPOSED (aligned) | |
| Name | CUSTOMER | name | MODEL_PROPOSED (aligned) | |
| CodeC | CUSTOMER | SSN | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Surname | CUSTOMER | surname | MODEL_PROPOSED (aligned) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| EMPLOYEE | PERFORMS | SHIFT | 1:N | We want to keep track of each employee's work shifts. | MODEL_PROPOSED (STRONG_EVIDENCE) |
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| RETAIL_STORE | Store Code | Existing | MODEL_PROPOSED (ER_model id) | |
| EMPLOYEE | CodeE | Existing | MODEL_PROPOSED (ER_model id) | |
| APPLIANCE | CodeA | Existing | MODEL_PROPOSED (ER_model id) | |
| SHIFT | Date | Existing | MODEL_PROPOSED (ER_model id) | |
| CUSTOMER | CodeC | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**`NEEDS_HUMAN_REVIEW` Candidates for This Document:**
- `[M1 ATTRIBUTE]` `Store Code` (owner: `RETAIL_STORE`) -> proposed `unique code` (`Multiple 'unique code' spans in doc.`)
- `[M1 ATTRIBUTE]` `CodeA` (owner: `APPLIANCE`) -> proposed `unique code` (`Multiple 'unique code' spans in doc.`)
- `[M1 ATTRIBUTE]` `RefrigeratorVolume` (owner: `REFRIGERATOR`) -> proposed `volume of the freezer and refrigerator compartments` (`Combined span in text.`)
- `[M1 ATTRIBUTE]` `FreezerVolume` (owner: `REFRIGERATOR`) -> proposed `volume of the freezer and refrigerator compartments` (`Combined span in text.`)
- `[M1 ATTRIBUTE]` `CooktopType` (owner: `COOKTOP`) -> proposed `type` (`Short generic noun.`)
- `[M2 REL]` `er2text_test09_rel05`: `PURCHASE` -> `CUSTOMER` proposed `N:1` (orig `1:N`) | To make [E1]purchases[/E1], store [E2]customers[/E2] must register with the store chain.

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

### Document `er2text_test10`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test10/description.txt`)
- **Reference ER Model:** `test_cases/test10/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test10`

**Original Paragraph:**
> We want to create the database for the restoration operations carried out at a museum. Each work of art is identified by a progressive number and the name of the author who made it; we also know the year of realization and the current quotation of the value of the work. 
Restoration operations are identified by a unique code and are characterized by the name of the operation. Restoration operations can be consolidation or recomposition. For the recomposition you know the list of tools to be used. For consolidation operations you know the material to be used.
The materials used in the restoration operations are identified by a unique code and are characterized by the name and a description. For each material, the database stores the suppliers to whom the museum is addressed and the date of the last relative supply. Each supplier is identified by the VAT number and characterized by a telephone number and an email address (if available). Consider that each material can be supplied by multiple suppliers and that each supplier can provide multiple materials. 
In the databases you want to store the restoration operations carried out over time on each work of art. Consider that, on the same work of art, the same restoration operation can be carried out several times, on different dates, and that different restoration operations can be carried out on the same date. Also consider that the same restoration operation can be performed on several works of art on the same day, but only once a day for each work of art. The cost of restoration operations varies over time. You want to keep track of the cost assumed by each restoration operation in different time intervals (characterized by start date and end date).

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| RESTORATION_OPERATION | restoration operations | MODEL_PROPOSED (aligned) | |
| RECOMPOSITION | recomposition | MODEL_PROPOSED (aligned) | |
| CONSOLIDATION | consolidation | MODEL_PROPOSED (aligned) | |
| ARTWORK | work of art | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| MATERIAL | material | MODEL_PROPOSED (aligned) | |
| SUPPLIER | suppliers | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| Nome | RESTORATION_OPERATION | name of the operation | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Tools | RECOMPOSITION | tools | MODEL_PROPOSED (aligned) | |
| Number | ARTWORK | number | MODEL_PROPOSED (aligned) | |
| Author | ARTWORK | author | MODEL_PROPOSED (aligned) | |
| Year | ARTWORK | year | MODEL_PROPOSED (aligned) | |
| Quotation | ARTWORK | quotation | MODEL_PROPOSED (aligned) | |
| Name | MATERIAL | name | MODEL_PROPOSED (aligned) | |
| Description | MATERIAL | description | MODEL_PROPOSED (aligned) | |
| VAT | SUPPLIER | VAT | MODEL_PROPOSED (aligned) | |
| Phone | SUPPLIER | telephone number | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Email | SUPPLIER | email | MODEL_PROPOSED (aligned) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| RESTORATION_OPERATION | CodR | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME1 | DataI | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME2 | DateR | Existing | MODEL_PROPOSED (ER_model id) | |
| ARTWORK | Number | Existing | MODEL_PROPOSED (ER_model id) | |
| ARTWORK | Author | Existing | MODEL_PROPOSED (ER_model id) | |
| MATERIAL | CodM | Existing | MODEL_PROPOSED (ER_model id) | |
| SUPPLIER | VAT | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**`NEEDS_HUMAN_REVIEW` Candidates for This Document:**
- `[M1 ATTRIBUTE]` `CodR` (owner: `RESTORATION_OPERATION`) -> proposed `unique code` (`Multiple 'unique code' spans in doc.`)
- `[M1 ATTRIBUTE]` `CodM` (owner: `MATERIAL`) -> proposed `unique code` (`Multiple 'unique code' spans in doc.`)
- `[M2 REL]` `er2text_test10_rel02`: `CONSOLIDATION` -> `MATERIAL` proposed `N:1` (orig `1:N`) | For [E1]consolidation[/E1] operations you know the [E2]material[/E2] to be used.
- `[M2 REL]` `er2text_test10_rel03`: `MATERIAL` -> `SUPPLIER` proposed `M:N` (orig `M:N`) | For each [E1]material[/E1], the database stores the [E2]suppliers[/E2] to whom the museum is addressed and the date of the last relative supply.

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

### Document `er2text_test11`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test11/description.txt`)
- **Reference ER Model:** `test_cases/test11/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test11`

**Original Paragraph:**
> You are requested to create a database for the management of a free-floating e-scooter sharing rental company working in the city of Torino. E-scooter are rented for short trips within the urban area.
●        Each e-scooter is identified by a unique code and it is characterized by the model and by the date of purchase by the company. For each scooter also its current geographical position (expressed as geographical coordinates) in the city area is available.
●        Company users are identified by a unique code. For each user also the name, surname and birthdate are known. In addition, a reference credit card number is available for each user.
●        Several membership fees are possible. Each membership fee is identified by a unique code and characterized by a name, a short description, the list of the necessary requirements, and the amount. For each user the corresponding membership fee is known.
●        We want to record in the database the list of users who rented each e-scooter on each date. Consider that (1) each user can rent different e-scooters on the same day and (2) the same e-scooter can be rented by more than one user on the same day.
●        We also want to record in the database the list of dates when each e-scooter has been out of order. For each date when the e-scooter was out of order a brief description of the reason is also stored.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| E_SCOOTER | e-scooter | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| USER | users | MODEL_PROPOSED (aligned) | |
| MEMBERSHIP_FEE | membership fees | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| Model | E_SCOOTER | model | MODEL_PROPOSED (aligned) | |
| Purchase_date | E_SCOOTER | date of purchase | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| geo_position | E_SCOOTER | geographical position | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Name | USER | name | MODEL_PROPOSED (aligned) | |
| Surname | USER | surname | MODEL_PROPOSED (aligned) | |
| BirthDate | USER | birthdate | MODEL_PROPOSED (aligned) | |
| Credit_Card | USER | credit card | MODEL_PROPOSED (aligned) | |
| Name | MEMBERSHIP_FEE | name | MODEL_PROPOSED (aligned) | |
| Description | MEMBERSHIP_FEE | description | MODEL_PROPOSED (aligned) | |
| Requirements | MEMBERSHIP_FEE | requirements | MODEL_PROPOSED (aligned) | |
| Amount | MEMBERSHIP_FEE | amount | MODEL_PROPOSED (aligned) | |
| Date | TIME1 | date | MODEL_PROPOSED (aligned) | |
| Date | TIME2 | date | MODEL_PROPOSED (aligned) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| USER | PAY | MEMBERSHIP_FEE | N:1 | For each user the corresponding membership fee is known. | MODEL_PROPOSED (STRONG_EVIDENCE) |
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| E_SCOOTER | ESCode | Existing | MODEL_PROPOSED (ER_model id) | |
| USER | UCode | Existing | MODEL_PROPOSED (ER_model id) | |
| MEMBERSHIP_FEE | MFCode | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME1 | Date | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME2 | Date | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**`NEEDS_HUMAN_REVIEW` Candidates for This Document:**
- `[M1 ATTRIBUTE]` `ESCode` (owner: `E_SCOOTER`) -> proposed `unique code` (`Multiple 'unique code' spans in doc.`)
- `[M1 ATTRIBUTE]` `UCode` (owner: `USER`) -> proposed `unique code` (`Multiple 'unique code' spans in doc.`)
- `[M1 ATTRIBUTE]` `MFCode` (owner: `MEMBERSHIP_FEE`) -> proposed `unique code` (`Multiple 'unique code' spans in doc.`)

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

### Document `er2text_test12`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test12/description.txt`)
- **Reference ER Model:** `test_cases/test12/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test12`

**Original Paragraph:**
> You are requested to design database for the management of a company specializing in online services such as movie rental, online music, video games. 

Each service is identified by a unique code and is characterized by its name and a textual description. The company offers packages for each service. Each package is uniquely identified by a progressive number within the reference service and is characterized by a name, the monthly subscription cost and a description of the contractual conditions. For each service, the company can offer multiple packages.  

Users of the services are characterized by their tax code, name, surname and telephone number. For business users, the VAT number and company name are also stored. 

It is requested to keep track of all the subscriptions that have been taken out over time by users for the different packages.  For each subscription, the user, the package, and the subscription period (start date and end date) are stored. Assume that the same user can subscribe to several packages, even at the same time.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| SERVICE | services | MODEL_PROPOSED (aligned) | |
| USER | Users | MODEL_PROPOSED (aligned) | |
| BUSINESS | business | MODEL_PROPOSED (aligned) | |
| TIME | time | MODEL_PROPOSED (aligned) | |
| PACKAGE | packages | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| SID | SERVICE | unique code | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Name | SERVICE | name | MODEL_PROPOSED (aligned) | |
| Description | SERVICE | description | MODEL_PROPOSED (aligned) | |
| TaxID | USER | tax code | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Name | USER | name | MODEL_PROPOSED (aligned) | |
| Surname | USER | surname | MODEL_PROPOSED (aligned) | |
| VAT | BUSINESS | VAT | MODEL_PROPOSED (aligned) | |
| CompanyName | BUSINESS | company name | MODEL_PROPOSED (aligned) | |
| StartDate | TIME | start date | MODEL_PROPOSED (aligned) | |
| Number | PACKAGE | number | MODEL_PROPOSED (aligned) | |
| Name | PACKAGE | name | MODEL_PROPOSED (aligned) | |
| TermsConditions | PACKAGE | contractual conditions | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| MonthlyCost | PACKAGE | monthly subscription cost | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| PACKAGE | HAS | SERVICE | N:1 | The company offers packages for each service. | MODEL_PROPOSED (STRONG_EVIDENCE) |
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| SERVICE | SID | Existing | MODEL_PROPOSED (ER_model id) | |
| USER | TaxID | Existing | MODEL_PROPOSED (ER_model id) | |
| TIME | StartDate | Existing | MODEL_PROPOSED (ER_model id) | |
| PACKAGE | Number | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

### Document `er2text_test13`
- **Source ID:** `https://github.com/AndreaAvignone/ER2Text` (`test_cases/test13/description.txt`)
- **Reference ER Model:** `test_cases/test13/ER_model.txt` | **License:** `Apache-2.0`
- **Domain:** `er2text_test13`

**Original Paragraph:**
> You are requested to database for an airline company. 
Airports are identified by the IATA code and characterized by the name and the place in which it is located (city and country). 

Flights are identified by a unique code and the date on which the flight is operated. Each flight is also characterized by the departure and arrival airport, the time of departure and the duration of the flight. 

You want to keep track of the available tickets for each flight. Within each flight, each ticket is identified by a unique seat number, and is characterized by class and cost. 

The company's staff is divided into cabin crew and ground staff. The staff is identified by a serial number; Name, surname, telephone number and the list of languages spoken are also known. 

For the cabin crew, the qualification is known (Flight Assist, Assistant Manager, Captain, etc.). 
For ground staff, it is required to keep track of all work shifts carried out, memorizing the date on which the shift was carried out, in which time slot (start time and end time) and at which airport. Please note that ground staff can only work one shift on the same date.

**Entities**

| Entity Name | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|
| STAFF | staff | MODEL_PROPOSED (aligned) | |
| GROUND_STAFF | ground staff | MODEL_PROPOSED (aligned) | |
| CABIN_CREW | cabin crew | MODEL_PROPOSED (aligned) | |
| TICKET | tickets | MODEL_PROPOSED (aligned) | |
| AIRPORT | Airports | MODEL_PROPOSED (aligned) | |
| FLIGHT | Flights | MODEL_PROPOSED (aligned) | |
| SHIFT | shifts | MODEL_PROPOSED (aligned) | |
| | | HUMAN_ADDED | |
| | | HUMAN_ADDED | |

**Attributes**

| Attribute Name | Belongs To Entity | Evidence / Exact Text | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| Name | STAFF | name | MODEL_PROPOSED (aligned) | |
| Surname | STAFF | surname | MODEL_PROPOSED (aligned) | |
| Phone | STAFF | telephone number | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Spoken_languages | STAFF | languages spoken | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Qualification | CABIN_CREW | qualification | MODEL_PROPOSED (aligned) | |
| Seat | TICKET | seat | MODEL_PROPOSED (aligned) | |
| Cost | TICKET | cost | MODEL_PROPOSED (aligned) | |
| Class | TICKET | class | MODEL_PROPOSED (aligned) | |
| IATA | AIRPORT | IATA | MODEL_PROPOSED (aligned) | |
| Name | AIRPORT | name | MODEL_PROPOSED (aligned) | |
| DepTime | FLIGHT | time of departure | MODEL_PROPOSED (STRONG_EVIDENCE) | |
| Duration | FLIGHT | duration | MODEL_PROPOSED (aligned) | |
| Date | SHIFT | date | MODEL_PROPOSED (aligned) | |
| StartTime | SHIFT | start time | MODEL_PROPOSED (aligned) | |
| EndTime | SHIFT | end time | MODEL_PROPOSED (aligned) | |
| | | | HUMAN_ADDED | |
| | | | HUMAN_ADDED | |

**Relationships and Cardinalities**

| Entity 1 | Relationship | Entity 2 | Cardinality | Evidence / Exact Text | Status / Source |
|---|---|---|---|---|---|
| TICKET | HAS | FLIGHT | N:1 | You want to keep track of the available tickets for each flight. | MODEL_PROPOSED (STRONG_EVIDENCE) |
| | | | | | HUMAN_ADDED |
| | | | | | HUMAN_ADDED |

**Primary Keys**

| Entity | Primary Key Attribute | Existing / Synthetic | Status / Source | Reviewer Notes |
|---|---|---|---|---|
| STAFF | ID | Existing | MODEL_PROPOSED (ER_model id) | |
| TICKET | Seat | Existing | MODEL_PROPOSED (ER_model id) | |
| AIRPORT | IATA | Existing | MODEL_PROPOSED (ER_model id) | |
| FLIGHT | ID | Existing | MODEL_PROPOSED (ER_model id) | |
| FLIGHT | DepDate | Existing | MODEL_PROPOSED (ER_model id) | |
| SHIFT | Date | Existing | MODEL_PROPOSED (ER_model id) | |
| | | | HUMAN_ADDED | |

**`NEEDS_HUMAN_REVIEW` Candidates for This Document:**
- `[M1 ATTRIBUTE]` `ID` (owner: `STAFF`) -> proposed `serial number` (`Appears twice (STAFF serial number, FLIGHT unique code).`)
- `[M1 ATTRIBUTE]` `Location` (owner: `AIRPORT`) -> proposed `place in which it is located` (`Descriptive phrase.`)
- `[M1 ATTRIBUTE]` `ID` (owner: `FLIGHT`) -> proposed `serial number` (`Appears twice (STAFF serial number, FLIGHT unique code).`)
- `[M1 ATTRIBUTE]` `DepDate` (owner: `FLIGHT`) -> proposed `date on which the flight is operated` (`Descriptive phrase.`)
- `[M2 REL]` `er2text_test13_rel01`: `FLIGHT` -> `AIRPORT` proposed `N:1` (orig `1:N`) | Each [E1]flight[/E1] is also characterized by the departure and arrival [E2]airport[/E2], the time of departure and the duration of the flight.
- `[M2 REL]` `er2text_test13_rel03`: `GROUND_STAFF` -> `SHIFT` proposed `1:N` (orig `N:1`) | For [E1]ground staff[/E1], it is required to keep track of all work [E2]shifts[/E2] carried out, memorizing the date on which the shift was carried out, in which time slot (start time and end time) and at which airport.
- `[M2 REL]` `er2text_test13_rel04`: `SHIFT` -> `AIRPORT` proposed `N:1` (orig `1:N`) | For ground staff, it is required to keep track of all work [E1]shifts[/E1] carried out, memorizing the date on which the shift was carried out, in which time slot (start time and end time) and at which [E2]airport[/E2].

**Paragraph-Level Review Status:**
- Fully reviewed: NO
- Annotation complete: NO
- Missing entities or attributes: [blank]
- Missing relationships: [blank]
- Ambiguities and assumptions: [blank]
- Reviewer comments: [blank]

---

## Part B: Mendeley `NO_RELATION` Candidates (`53` `STRONG_EVIDENCE`)

These `53` unanimous (`3/3` human annotators) word-boundary co-occurring `NO_RELATION` pairs are reviewed in [`data/annotation/external_review/mendeley_negatives_candidates_review.csv`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/external_review/mendeley_negatives_candidates_review.csv) using `ACCEPT_NO_RELATION`, `REJECT`, or `UNCERTAIN`.

| Pair ID | Project | Entity 1 | Entity 2 | Status / Source | User Story |
|---|---|---|---|---|---|
| mendeley_camperplus_0026 | camperplus | camp | consent form | MODEL_PROPOSED (STRONG_EVIDENCE) | As a camp administrator, I want to be able to upload consent forms, so that campers or their parents can easily access the forms. |
| mendeley_camperplus_0032 | camperplus | camp | behavior | MODEL_PROPOSED (STRONG_EVIDENCE) | As a camp administrator, I want to be able to suspend a camper who had behavioral problems. |
| mendeley_camperplus_0061 | camperplus | parent | photo | MODEL_PROPOSED (STRONG_EVIDENCE) | As a parent, I want to be able to share any photos the camp has taken of my camper. |
| mendeley_camperplus_0078 | camperplus | parent | event | MODEL_PROPOSED (STRONG_EVIDENCE) | As a camp administrator, I want to be able to notify parents all at once, so that they can be notified of any upcoming events. |
| mendeley_camperplus_0081 | camperplus | activ | parent | MODEL_PROPOSED (STRONG_EVIDENCE) | As a parent, I want to be able to track my camper activity and schedule at camp, so that I can have peace of mind. |
| mendeley_camperplus_0089 | camperplus | camp | parent | MODEL_PROPOSED (STRONG_EVIDENCE) | As a camp administrator, I want to be able to upload consent forms, so that campers or their parents can easily access the forms. |
| mendeley_camperplus_0096 | camperplus | messag | camp | MODEL_PROPOSED (STRONG_EVIDENCE) | As a parent, I want to be able to message my camper counselors, so that I can voice my concerns or check on my camper progress. |
| mendeley_camperplus_0128 | camperplus | camper | rule | MODEL_PROPOSED (STRONG_EVIDENCE) | As a camp administrator, I want to be able to create, modify rules that campers and camp workers has to follow. |
| mendeley_camperplus_0153 | camperplus | activ | task | MODEL_PROPOSED (STRONG_EVIDENCE) | As a camp administrator, I want to be able to schedule tasks/activities for a specific camp group, so that I can track each groups daily/weekly and monthly activities. |
| mendeley_datahub_0190 | datahub | publisher | tag | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Publisher, I want to tag data package to create a snapshot of data on the registry server, so that that consumers can refer to it. |
| mendeley_datahub_0204 | datahub | consum | tag | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Publisher, I want to tag data package to create a snapshot of data on the registry server, so that that consumers can refer to it. |
| mendeley_datahub_0206 | datahub | exampl | consum | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Consumer, I want to see some example data packages quickly, so that I get a sense of what is on this site and if it is useful to look further. |
| mendeley_datahub_0208 | datahub | site | exampl | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Consumer, I want to see some example data packages quickly, so that I get a sense of what is on this site and if it is useful to look further. |
| mendeley_datahub_0223 | datahub | consum | site | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Consumer, I want to see some example data packages quickly, so that I get a sense of what is on this site and if it is useful to look further. |
| mendeley_datahub_0229 | datahub | data | exampl | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Publisher, I want to see real examples of published packages so that I can understand how useful and simple the data package format and the registry is. |
| mendeley_datahub_0232 | datahub | billing system | pricing plan | MODEL_PROPOSED (STRONG_EVIDENCE) | As an Admin, I want to have a pricing plan and billing system, so that that I can charge users and make my site sustainable. |
| mendeley_datahub_0246 | datahub | exampl | publisher | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Publisher, I want to see real examples of published packages so that I can understand how useful and simple the data package format and the registry is. |
| mendeley_frictionless_0268 | frictionless | julia | c | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Researcher, I want to get a Data Package into Julia in seconds, so that I can start using the data for doing analysis and visualizations. |
| mendeley_frictionless_0274 | frictionless | spss | c | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Researcher, I want to get a Data Package into SPSS in seconds, so that I can start using the data for doing analysis and visualizations. |
| mendeley_frictionless_0282 | frictionless | github | r | MODEL_PROPOSED (STRONG_EVIDENCE) | As a ResearcherPublisher, I want an integration with Zenodo, so that when I store my dataset in GitHub, I don’t have to retype descriptive information about my dataset. |
| mendeley_frictionless_0284 | frictionless | c | ckan | MODEL_PROPOSED (STRONG_EVIDENCE) | As a ResearcherPublisher, I want to publish Data Packages to CKAN, so that my data is findable, and I can have a data API. |
| mendeley_frictionless_0288 | frictionless | r | stata | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Researcher, I want to get a Data Package into STATA in seconds, so that I can start using the data for doing analysis and visualizations. |
| mendeley_frictionless_0304 | frictionless | excel | c | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Researcher, I want to get a Data Package into Excel in seconds, so that I can start using the data for doing analysis and visualizations. |
| mendeley_frictionless_0306 | frictionless | c | visual | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Developer, I want to get a Data Package into Node, so that I can start using the data for doing analysis and visualizations. |
| mendeley_frictionless_0318 | frictionless | user | c | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Publisher, I want to be able to provide a visualization of data in the Data Package, so that I can provide my analysis and show my work to users of the data. |
| mendeley_frictionless_0321 | frictionless | geographic data | r | MODEL_PROPOSED (STRONG_EVIDENCE) | As a ResearcherGovernment Publisher, I want to map lines in my dataset using geographic data in my dataset, so that my dataset is more engaging for non-technical users. |
| mendeley_frictionless_0332 | frictionless | c | node | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Developer, I want to get a Data Package into Node, so that I can start using the data for doing analysis and visualizations. |
| mendeley_frictionless_0334 | frictionless | r | julia | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Researcher, I want to get a Data Package into Julia in seconds, so that I can start using the data for doing analysis and visualizations. |
| mendeley_frictionless_0336 | frictionless | c | stata | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Researcher, I want to get a Data Package into STATA in seconds, so that I can start using the data for doing analysis and visualizations. |
| mendeley_frictionless_0350 | frictionless | excel | r | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Researcher, I want to get a Data Package into Excel in seconds, so that I can start using the data for doing analysis and visualizations. |
| mendeley_frictionless_0351 | frictionless | ckan | r | MODEL_PROPOSED (STRONG_EVIDENCE) | As a ResearcherPublisher, I want to publish Data Packages to CKAN, so that my data is findable, and I can have a data API. |
| mendeley_frictionless_0352 | frictionless | visual | user | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Publisher, I want to be able to provide a visualization of data in the Data Package, so that I can provide my analysis and show my work to users of the data. |
| mendeley_frictionless_0356 | frictionless | clojur | c | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Developer, I want to get a Data Package into Clojure in seconds, so that I can start using the data in doing analysis and visualizations. |
| mendeley_frictionless_0365 | frictionless | r | spss | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Researcher, I want to get a Data Package into SPSS in seconds, so that I can start using the data for doing analysis and visualizations. |
| mendeley_frictionless_0369 | frictionless | user | geographic data | MODEL_PROPOSED (STRONG_EVIDENCE) | As a ResearcherGovernment Publisher, I want to map lines in my dataset using geographic data in my dataset, so that my dataset is more engaging for non-technical users. |
| mendeley_frictionless_0374 | frictionless | clojur | visual | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Developer, I want to get a Data Package into Clojure in seconds, so that I can start using the data in doing analysis and visualizations. |
| mendeley_recycling_0447 | recycling | special wast | user | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to be able to view a map display of the special waste drop off sites around my area. |
| mendeley_unibath_0485 | unibath | research | virtual research environ | MODEL_PROPOSED (STRONG_EVIDENCE) | As a depositor, I want to deposit and maintain datasets through Virtual Research Environments and other workflow tools, so that I can continue to work with tools with which I'm familiar. |
| mendeley_zooniverse_0566 | zooniverse | video | ringback ton | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to search and discover music or ringback tones similar to a given music video based on content similarity. |
| mendeley_zooniverse_0567 | zooniverse | annot | comment | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Zooniverse admin, I want to assess how interesting or appealing or complex a picture is based on automated analysis, citizen annotations, and comments on Talk. |
| mendeley_zooniverse_0569 | zooniverse | topic | annot | MODEL_PROPOSED (STRONG_EVIDENCE) | As an admin, I want to annotate news video segments and extract a topic for each segment. |
| mendeley_zooniverse_0596 | zooniverse | broadcaster logo | user | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to identify broadcaster logos in videos, and receive related information about them. |
| mendeley_zooniverse_0600 | zooniverse | user | imag | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to search and discover music by exploiting enriched metadata and image tags, so that I find related artists, new genre, or other relevant listening path. |
| mendeley_zooniverse_0631 | zooniverse | user | fingerprint | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to search and discover music using content identification or fingerprinting. |
| mendeley_zooniverse_0639 | zooniverse | monument | user | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to walk around, access content using a geographical map and be informed if there are videos covering the area, monuments or any other relevant point of interest. |
| mendeley_zooniverse_0652 | zooniverse | area | point of interest | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to walk around, access content using a geographical map and be informed if there are videos covering the area, monuments or any other relevant point of interest. |
| mendeley_zooniverse_0668 | zooniverse | user | segment | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to view thumbnail sequences of video segments. |
| mendeley_zooniverse_0697 | zooniverse | user | area | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to receive content recommendations based on most relevant news events in my area. |
| mendeley_zooniverse_0698 | zooniverse | fingerprint | content identif | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to search and discover music using content identification or fingerprinting. |
| mendeley_zooniverse_0715 | zooniverse | monument | point of interest | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to walk around, access content using a geographical map and be informed if there are videos covering the area, monuments or any other relevant point of interest. |
| mendeley_zooniverse_0721 | zooniverse | user | content identif | MODEL_PROPOSED (STRONG_EVIDENCE) | As a user, I want to search and discover music using content identification or fingerprinting. |
| mendeley_zooniverse_0724 | zooniverse | segment | annot | MODEL_PROPOSED (STRONG_EVIDENCE) | As an admin, I want to annotate news video segments and extract a topic for each segment. |
| mendeley_zooniverse_0727 | zooniverse | area | imag | MODEL_PROPOSED (STRONG_EVIDENCE) | As a Zooniverse admin, I want to detect important features such as areas of flooding, damage, temporary shelters, blocked roads etc in the satellite images. |
