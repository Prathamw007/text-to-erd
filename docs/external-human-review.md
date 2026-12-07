# External Dataset Human-Review Worksheet (`docs/external-human-review.md`)

**Date:** 2026-12-05  
**Review Files:**
- [`data/annotation/external_review/er2text_model2_review.csv`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/external_review/er2text_model2_review.csv) (29 grounded ER2Text Model 2 pairs)
- [`data/annotation/external_review/er2text_model1_ungrounded_review.csv`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/external_review/er2text_model1_ungrounded_review.csv) (12 ungrounded entities + 78 ungrounded attributes)
- [`data/annotation/external_review/mendeley_binary_feasibility.json`](file:///Users/pratham/Desktop/Projects/text-to-erd/data/annotation/external_review/mendeley_binary_feasibility.json) (Mendeley 730-pair binary-existence audit)

---

## 1. ER2Text Model 2 Review Worksheet (All 29 Grounded Relationships)

Review each sentence-grounded pair below. **Do not** assume the inferred cardinality is right; verify against the sentence text and `ER_model.txt`.

### M2-01: `er2text_test01_rel01` (`er2text_test01`)
- **Entity Pair (`E1 -> E2`):** `MULTIMEDIA_CONTENT` -> `USER` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one external']` (`predicate_hint`: `PROVIDE`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** [E1]Multimedia contents[/E1] are provided by platform [E2]users[/E2].
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-02: `er2text_test02_rel01` (`er2text_test02`)
- **Entity Pair (`E1 -> E2`):** `CONSULTATION` -> `PERSON` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one']` (`predicate_hint`: `PERFORM`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** Each [E1]consultation[/E1] of a book is characterized by the [E2]person[/E2] who made it, the date on which it was made, the required book, and the state of wear of the book when withdrawn by the person for consultation.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-03: `er2text_test02_rel02` (`er2text_test02`)
- **Entity Pair (`E1 -> E2`):** `CONSULTATION` -> `BOOK` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one external id']` (`predicate_hint`: `OF`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** We want to create the database for the [E1]consultation[/E1] of historical [E2]books[/E2] in a museum by some scholars.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-04: `er2text_test02_rel03` (`er2text_test02`)
- **Entity Pair (`E1 -> E2`):** `BOOK` -> `AUTHOR` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['one..many', 'one..many']` (`predicate_hint`: `AUTHOR_OF`)
- **Inferred Cardinality:** `M:N`
- **Marked Sentence:** The [E1]books[/E1] available at the museum are characterized by the ISBN, the title and the list of co-[E2]authors[/E2] of the book.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-05: `er2text_test03_rel01` (`er2text_test03`)
- **Entity Pair (`E1 -> E2`):** `RENTAL` -> `MEMBER` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one']` (`predicate_hint`: `DO`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** You want to keep track of the boat [E1]rentals[/E1] made by [E2]members[/E2].
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-06: `er2text_test03_rel02` (`er2text_test03`)
- **Entity Pair (`E1 -> E2`):** `BOAT` -> `RENTAL` (direction flipped to match text order: `False`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one external id']` (`predicate_hint`: `OF`)
- **Inferred Cardinality:** `N:1`
- **Marked Sentence:** We want to create the database for the management of [E1]boat[/E1] [E2]rental[/E2] at a sports club.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-07: `er2text_test03_rel03` (`er2text_test03`)
- **Entity Pair (`E1 -> E2`):** `BOAT` -> `MANUFACTURER` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['one..many', 'one..one']` (`predicate_hint`: `PRODUCED`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** Each [E1]boat[/E1] is identified by a unique numerical code and is characterized by the name of the [E2]manufacturer[/E2] and the year of construction.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-08: `er2text_test04_rel01` (`er2text_test04`)
- **Entity Pair (`E1 -> E2`):** `EXAM` -> `PATIENT` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one external id']` (`predicate_hint`: `FOR`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** The database must register all [E1]exams[/E1] that were performed on [E2]patients[/E2].
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-09: `er2text_test04_rel02` (`er2text_test04`)
- **Entity Pair (`E1 -> E2`):** `EXAM` -> `SCANNER` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one']` (`predicate_hint`: `ON`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** For each [E1]exam[/E1], you are requested to store the patient who performed the exam, the exam date start and end time, the single technician who supervised the exam and the [E2]scanner[/E2] on which it was executed.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-10: `er2text_test04_rel03` (`er2text_test04`)
- **Entity Pair (`E1 -> E2`):** `TECHNICIAN` -> `EXAM` (direction flipped to match text order: `False`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one']` (`predicate_hint`: `PERFORMS`)
- **Inferred Cardinality:** `N:1`
- **Marked Sentence:** Staff can be either [E1]technicians[/E1] (that take and supervise the [E2]exams[/E2]), radiologists or engineers (that monitor the equipment).
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-11: `er2text_test04_rel04` (`er2text_test04`)
- **Entity Pair (`E1 -> E2`):** `RADIOLOGIST` -> `REFRESHER_COURSE` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['one..many', 'zero..many']` (`predicate_hint`: `TAKES`)
- **Inferred Cardinality:** `M:N`
- **Marked Sentence:** [E1]Radiologists[/E1] can take [E2]refresher courses[/E2].
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-12: `er2text_test05_rel01` (`er2text_test05`)
- **Entity Pair (`E1 -> E2`):** `REPORT` -> `ADMINISTRATOR` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one']` (`predicate_hint`: `MANAGES`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** In the event of problems, users can send [E1]reports[/E1] to cluster [E2]administrators[/E2].
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-13: `er2text_test05_rel02` (`er2text_test05`)
- **Entity Pair (`E1 -> E2`):** `USER` -> `REPORT` (direction flipped to match text order: `False`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one external id']` (`predicate_hint`: `PERFORMS`)
- **Inferred Cardinality:** `N:1`
- **Marked Sentence:** In the event of problems, [E1]users[/E1] can send [E2]reports[/E2] to cluster administrators.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-14: `er2text_test05_rel03` (`er2text_test05`)
- **Entity Pair (`E1 -> E2`):** `ADMINISTRATOR` -> `PERMISSION` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['one..many', 'one..many']` (`predicate_hint`: `HAS`)
- **Inferred Cardinality:** `M:N`
- **Marked Sentence:** Cluster [E1]administrators[/E1]  are identified by a unique code; they are described by their first name, last name, list of phone numbers, and list of [E2]permissions[/E2] they have on the cluster.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-15: `er2text_test07_rel01` (`er2text_test07`)
- **Entity Pair (`E1 -> E2`):** `CITY` -> `AREA` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['one..one external id', 'one..many']` (`predicate_hint`: `BELONG`)
- **Inferred Cardinality:** `N:1`
- **Marked Sentence:** Each [E1]city[/E1] is divided into [E2]areas[/E2] identified by a unique alphanumeric code within the city and described by the bounding box coordinates (i.e., topx, topy, bottomx, bottomy).
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-16: `er2text_test08_rel01` (`er2text_test08`)
- **Entity Pair (`E1 -> E2`):** `VOLUME` -> `NEWSPAPER` (direction flipped to match text order: `False`)
- **Original `ER_model.txt` Participations:** `['one..one external', 'zero..many']` (`predicate_hint`: `OF`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** The [E1]volumes[/E1] published for each [E2]newspaper[/E2] are identified by a unique progressive number within the reference newspaper and are characterized by the year and month of publication and the name of the editorial board member who oversaw the publication of that volume.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-17: `er2text_test08_rel02` (`er2text_test08`)
- **Entity Pair (`E1 -> E2`):** `VOLUME` -> `MEMBER` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one']` (`predicate_hint`: `EDITS`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** The [E1]volumes[/E1] published for each newspaper are identified by a unique progressive number within the reference newspaper and are characterized by the year and month of publication and the name of the editorial board [E2]member[/E2] who oversaw the publication of that volume.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-18: `er2text_test08_rel03` (`er2text_test08`)
- **Entity Pair (`E1 -> E2`):** `VOLUME` -> `ARTICLE` (direction flipped to match text order: `False`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one external id']` (`predicate_hint`: `IN`)
- **Inferred Cardinality:** `N:1`
- **Marked Sentence:** Within each [E1]volume[/E1], [E2]articles[/E2] are published.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-19: `er2text_test09_rel02` (`er2text_test09`)
- **Entity Pair (`E1 -> E2`):** `EMPLOYEE` -> `SHIFT` (direction flipped to match text order: `False`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one external id']` (`predicate_hint`: `PERFORMS`)
- **Inferred Cardinality:** `N:1`
- **Marked Sentence:** We want to keep track of each [E1]employee[/E1]'s work [E2]shifts[/E2].
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-20: `er2text_test09_rel05` (`er2text_test09`)
- **Entity Pair (`E1 -> E2`):** `PURCHASE` -> `CUSTOMER` (direction flipped to match text order: `False`)
- **Original `ER_model.txt` Participations:** `['one..one', 'zero..many']` (`predicate_hint`: `FOR`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** To make [E1]purchases[/E1], store [E2]customers[/E2] must register with the store chain.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-21: `er2text_test10_rel02` (`er2text_test10`)
- **Entity Pair (`E1 -> E2`):** `CONSOLIDATION` -> `MATERIAL` (direction flipped to match text order: `False`)
- **Original `ER_model.txt` Participations:** `['one..one', 'zero..many']` (`predicate_hint`: `USE`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** For [E1]consolidation[/E1] operations you know the [E2]material[/E2] to be used.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-22: `er2text_test10_rel03` (`er2text_test10`)
- **Entity Pair (`E1 -> E2`):** `MATERIAL` -> `SUPPLIER` (direction flipped to match text order: `False`)
- **Original `ER_model.txt` Participations:** `['one..many', 'one..many']` (`predicate_hint`: `SUPPLY`)
- **Inferred Cardinality:** `M:N`
- **Marked Sentence:** For each [E1]material[/E1], the database stores the [E2]suppliers[/E2] to whom the museum is addressed and the date of the last relative supply.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-23: `er2text_test11_rel01` (`er2text_test11`)
- **Entity Pair (`E1 -> E2`):** `USER` -> `MEMBERSHIP_FEE` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['zero..many', 'one..one']` (`predicate_hint`: `PAY`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** For each [E1]user[/E1] the corresponding [E2]membership fee[/E2] is known.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-24: `er2text_test12_rel01` (`er2text_test12`)
- **Entity Pair (`E1 -> E2`):** `PACKAGE` -> `SERVICE` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['one..many', 'one..one external id']` (`predicate_hint`: `HAS`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** The company offers [E1]packages[/E1] for each [E2]service[/E2].
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-25: `er2text_test13_rel01` (`er2text_test13`)
- **Entity Pair (`E1 -> E2`):** `FLIGHT` -> `AIRPORT` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['one..many', 'one..one']` (`predicate_hint`: `FROM`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** Each [E1]flight[/E1] is also characterized by the departure and arrival [E2]airport[/E2], the time of departure and the duration of the flight.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-26: `er2text_test13_rel02` (`er2text_test13`)
- **Entity Pair (`E1 -> E2`):** `FLIGHT` -> `AIRPORT` (direction flipped to match text order: `False`)
- **Original `ER_model.txt` Participations:** `['one..one', 'one..many']` (`predicate_hint`: `TO`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** Each [E1]flight[/E1] is also characterized by the departure and arrival [E2]airport[/E2], the time of departure and the duration of the flight.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-27: `er2text_test13_rel03` (`er2text_test13`)
- **Entity Pair (`E1 -> E2`):** `GROUND_STAFF` -> `SHIFT` (direction flipped to match text order: `False`)
- **Original `ER_model.txt` Participations:** `['one..many', 'one..one external id']` (`predicate_hint`: `OF`)
- **Inferred Cardinality:** `N:1`
- **Marked Sentence:** For [E1]ground staff[/E1], it is required to keep track of all work [E2]shifts[/E2] carried out, memorizing the date on which the shift was carried out, in which time slot (start time and end time) and at which airport.
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-28: `er2text_test13_rel04` (`er2text_test13`)
- **Entity Pair (`E1 -> E2`):** `SHIFT` -> `AIRPORT` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['one..many', 'one..one']` (`predicate_hint`: `AT`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** For ground staff, it is required to keep track of all work [E1]shifts[/E1] carried out, memorizing the date on which the shift was carried out, in which time slot (start time and end time) and at which [E2]airport[/E2].
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

### M2-29: `er2text_test13_rel05` (`er2text_test13`)
- **Entity Pair (`E1 -> E2`):** `TICKET` -> `FLIGHT` (direction flipped to match text order: `True`)
- **Original `ER_model.txt` Participations:** `['one..many', 'one..one external id']` (`predicate_hint`: `HAS`)
- **Inferred Cardinality:** `1:N`
- **Marked Sentence:** You want to keep track of the available [E1]tickets[/E1] for each [E2]flight[/E2].
- **Human-verified relationship:** [blank]
- **Human-verified cardinality:** [blank]
- **Label correct?:** [blank]
- **Ambiguity present?:** [blank]
- **Reviewer comments:** [blank]

---

## 2. ER2Text Model 1 Ungrounded Entities (12) & Attributes (78)

The items below exist in `ER_model.txt` but could not be matched to exact literal substrings in `description.txt` (e.g., reified `TIME*` entities, subtype names, or abbreviated codes like `UCode` vs. *"a unique code"*). **Do not fabricate offsets** — locate the exact substring in `description.txt` or mark `not_present_in_text = Yes` in `er2text_model1_ungrounded_review.csv`.

### `er2text_test01` (Ungrounded: 2 entities, 3 attributes)
> **Description (`test_cases/test1/description.txt`):** You are requested to create a database for management of a platform providing multimedia contents. Describe the Entity-Relationship diagram addressing the following specifications.
Platform users are identified by a unique code and characterized by nickname, email address, and their facebook page (if available). For users who financially support the platform, the sponsorship fee paid by the user is available.
The multimedia contents available through the platform are pictures, videos, and audios. Multimedia contents are provided by platform users. Each multimedia content is identified by means of a numeric code and by the user who provided that content. Each multimedia content is also characterized by a name, a short textual description, and a list of keyworks. Additional information is available for each content type. Specifically, for audios the duration in minutes is available, for photos the format (e.g., png or jpeg) is given, and for videos both the duration in minutes and the resolution are known.
The database must record when each user connected to the platform. Specifically, for each user, the database must record the dates when the user was connected to the platform and the total number of minutes the user was connected to the platform on each date.

- **Ungrounded Entities:** `SUPPORTER`, `TIME`
- **Ungrounded Attributes:** `USER.UCode`, `MULTIMEDIA_CONTENT.MCCode`, `MULTIMEDIA_CONTENT.Keywords`
- **Exact missing spans / notes:** [blank]

### `er2text_test02` (Ungrounded: 1 entities, 6 attributes)
> **Description (`test_cases/test2/description.txt`):** We want to create the database for the consultation of historical books in a museum by some scholars. To consult the books each person must register at the museum and acquire a card. Persons are identified by the identification code of the card; you also know the name, surname, a telephone number, an e-mail address, and the address of the facebook page (if available). 
The books available at the museum are characterized by the ISBN, the title and the list of co-authors of the book. For each book the list of titles of the chapters of the book is also known. If the book is part of a series, you also know the name of the series and the number that characterizes the book within the series. Each author is identified by a unique code and characterized by the name, surname and any eventual pseudonym used to write.
Each consultation of a book is characterized by the person who made it, the date on which it was made, the required book, and the state of wear of the book when withdrawn by the person for consultation. Consider that the same book can be consulted by at most one person on each day. Consider also that the same person can consult several different books in the same day and can consult the same book several times but on different dates.

- **Ungrounded Entities:** `SERIES_BOOK`
- **Ungrounded Attributes:** `PERSON.Num_card`, `PERSON.Phone`, `PERSON.Email`, `SERIES_BOOK.SeriesName`, `SERIES_BOOK.BookNumber`, `AUTHOR.CodA`
- **Exact missing spans / notes:** [blank]

### `er2text_test03` (Ungrounded: 1 entities, 7 attributes)
> **Description (`test_cases/test3/description.txt`):** We want to create the database for the management of boat rental at a sports club. To rent a boat you  need to become a member of the sports club by signing a membership card.  The members of the club are characterized by the number of the membership card, the name, the surname, a telephone number, and the number of the nautical license (if available). 
Each boat is identified by a unique numerical code and is characterized by the name of the manufacturer and the year of construction.  For boats that have cabins, the list of optionals mounted on board (such as GPS, fridge, shower, oven, etc.) are known.  Each manufacturer is identified by a unique code and is characterized by the name and address of the registered office.You want to keep track of the boat rentals made by members. Each rental is characterized by the rented boat, the date on which the rental was made, the partner who made the rental and the rental cost.  Consider that a boat can be rented by at most one member on each day. Also consider that the same member can rent several different boats on the same day, and can rent the same boat several times but on different dates.

- **Ungrounded Entities:** `WITH_CABIN`
- **Ungrounded Attributes:** `MEMBER.Num_card`, `MEMBER.Phone`, `MEMBER.Licence`, `BOAT.ConstructionYear`, `BOAT.CodB`, `MANUFACTURER.MName`, `MANUFACTURER.CodM`
- **Exact missing spans / notes:** [blank]

### `er2text_test04` (Ungrounded: 0 entities, 9 attributes)
> **Description (`test_cases/test4/description.txt`):** You are requested to design the database of a medical screening center that performs radiology examinations. 
Staff working at the radiology department are identified by a unique code and they are characterized by name and surname. Staff can be either technicians (that take and supervise the exams), radiologists or engineers (that monitor the equipment). For technicians, the list of qualifications (if available) is known, whereas for radiologists the years of experience are known. 
Patients attending the screening center are identified by their SSN, and they are characterized by name, surname, date of birth, and phone number. 
Several scanners are available at the screening center. Each scanner is characterized by a unique identifier, the vendor, and optionally the date of the last software update. 
The database must register all exams that were performed on patients. For each exam, you are requested to store the patient who performed the exam, the exam date start and end time, the single technician who supervised the exam and the scanner on which it was executed. Additionally, the exam is characterized by its status (indicating whether the exam was complete or not) and possibly a list of symptoms reported by the patient. A patient can take multiple exams on the same date, but at different times. 
The database must also register all calibrations that were performed on each scanner. For each calibration performed on a scanner, the date, start time, end time and result are known. An engineer can calibrate multiple scanners, also on the same date. Multiple engineers may be required to perform a calibration on the same scanner, also on the same date. However, the same engineer may be required to calibrate the same scanner only once a day.
Radiologists can take refresher courses. A refresher course is identified by a unique identifier, and is associated with a title, the list of topics and the number of credits awarded. A radiologist can take multiple refresher courses, but she/he can take each course only once. For each radiologist and course, you need to register the date the course was taken and the evaluation the radiologist received at the end.

- **Ungrounded Attributes:** `EXAM.Symptoms (optional`, `EXAM.multi)`, `SCANNER.SID`, `STAFF.StaffID`, `TECHNICIAN.Qualifications (optional`, `TECHNICIAN.multi)`, `RADIOLOGIST.YearsExperience`, `REFRESHER_COURSE.CourseID`, `REFRESHER_COURSE.NumberCredits`
- **Exact missing spans / notes:** [blank]

### `er2text_test05` (Ungrounded: 0 entities, 7 attributes)
> **Description (`test_cases/test5/description.txt`):** You are requested to create the database for managing a cluster of servers.
Each server  in the cluster is identified by a unique code and its brand, date of purchase, and IP address are known. Servers can be of the following types: CPU-equipped servers, GPU-equipped servers or both. For servers with CPUs, the number of CPUs and the amount of RAM available (in GB) are known. For servers with GPUs, the number of GPUs and the amount of VRAM available (in GB) are known.
Users who access the cluster are identified by their tax ID; the email address and a telephone number (if available) are known.
It is requested to track user utilization  only for servers with at least one GPU. Each period of use is described by the GPU server that was  used, the user who used it, the period of use (indicated by the start date and time, and the end date and time) and the cost of use. Consider  that each user can use the same GPU server multiple times over different periods of time,    and that multiple different users  can use the same GPU server at the same time. 
In the event of problems, users can send reports to cluster administrators. Each report is characterized by the user who sent it, a timestamp indicating the instant in which the report was sent, the   administrator who will have to manage it and a brief description. Consider that at any time (timestamp) each user can send only one report; The same administrator can handle multiple reports at the same time.
Cluster administrators  are identified by a unique code; they are described by their first name, last name, list of phone numbers, and list of permissions they have on the cluster. Each permission is identified by a unique code and is characterized by a textual description. For each administrator you want to memorize the reason for which each permission was assigned.

- **Ungrounded Attributes:** `ADMINISTRATOR.Surname`, `ADMINISTRATOR.CodeA`, `SERVER.PurchaseDate`, `CPU.NumCPUs`, `GPU.NumGPUs`, `TIME.StartTime`, `USER.CodeU`
- **Exact missing spans / notes:** [blank]

### `er2text_test07` (Ungrounded: 0 entities, 6 attributes)
> **Description (`test_cases/test7/description.txt`):** The police need to design a database to collect information about the control of territory perfomed by its officers. Design the Entity-Relationship diagram according to the following specifications:
Police officers are characterized by a unique alphanumeric code, first name, last name, birth date, email, and list of phone numbers. 
Cities of the territory are identified by a unique code and characterized by name, size in squared km, and total population. Each city is divided into areas identified by a unique alphanumeric code within the city and described by the bounding box coordinates (i.e., topx, topy, bottomx, bottomy).
Officers monitor the areas of the territory. The database must keep track of the time periods in which each officer monitors an area. A time period is described by the start date, start time, end date (if available), and end time (if available). Each officer can monitor serval areas in the same time period, and the same area can be monitored by different officers.

- **Ungrounded Attributes:** `OFFICER.PID`, `OFFICER.Surname`, `OFFICER.Tel`, `AREA.CodC`, `CITY.IdC`, `TIME.StarTime`
- **Exact missing spans / notes:** [blank]

### `er2text_test08` (Ungrounded: 1 entities, 9 attributes)
> **Description (`test_cases/test8/description.txt`):** We want to create a database for an online newspaper publisher.
The newspapers published by the publisher are identified by a unique code, and their name and year of foundation are known.
Members of the editorial board of the newspapers are identified by their email address, and their name, surname, and a phone number (if available) are known.
For each member of the editorial board, we want to keep track of the roles held in each newspaper and the periods (start date and end date) during which they held that role. Consider that, during the same period, each member of the board can hold a role in different newspapers but cannot hold multiple roles in the same newspaper. A member of the editorial board can hold the same role multiple times for the same newspaper.
The volumes published for each newspaper are identified by a unique progressive number within the reference newspaper and are characterized by the year and month of publication and the name of the editorial board member who oversaw the publication of that volume.
Within each volume, articles are published. Each article is identified by a unique code within the reference volume and is characterized by the title, the number of pages, and the list of authors. Articles can be freely accessible or paid. For freely accessible articles, the type of access is known (for example, "Bronze," "Gold," or "Diamond"), while for paid articles, the cost to purchase the article is known.

- **Ungrounded Entities:** `FREE_ACCCESS`
- **Ungrounded Attributes:** `MEMBER.Telephone`, `TIME.Initial_Date`, `NEWSPAPER.Fondation_year`, `NEWSPAPER.CodN`, `NEWSPAPER.NewsPaperName`, `VOLUME.Num_Vol`, `ARTICLE.CodA`, `ARTICLE.Num_pages`, `PAID_ARTICLES.Price`
- **Exact missing spans / notes:** [blank]

### `er2text_test09` (Ungrounded: 1 entities, 8 attributes)
> **Description (`test_cases/test9/description.txt`):** We want to create a database for a chain of kitchen appliance stores.
The stores are identified by a unique code, and their address is known, described by street, house number, and city, along with a phone number.
The kitchen appliances are identified by a unique code, and their brand, model name, and selling price are known. For refrigerators, the volume of the freezer and refrigerator compartments is known, while for cooktops, the type (e.g., gas or induction) and the number of burners are known.
To make purchases, store customers must register with the store chain. Each customer is characterized by SSN, name, surname, and optionally an email address.
Employees at the stores are identified by their employee number, and their name, surname, and hiring date are known. We want to keep track of each employee's work shifts. Work shifts are characterized by date, start time, and end time. Each employee can work only one shift per day, and this shift is carried out at only one store.
Customers make purchases at the stores. Each purchase is characterized by the customer, the purchase timestamp, the store where it was made, and the list of appliances, along with their quantities, that were purchased. It is assumed that a customer cannot make multiple purchases at the same time.

- **Ungrounded Entities:** `RETAIL_STORE`
- **Ungrounded Attributes:** `RETAIL_STORE.Store Code`, `EMPLOYEE.CodeE`, `APPLIANCE.CodeA`, `REFRIGERATOR.RefrigeratorVolume`, `REFRIGERATOR.FreezerVolume`, `COOKTOP.CooktopType`, `COOKTOP.NumberBurners`, `CUSTOMER.CodeC`
- **Exact missing spans / notes:** [blank]

### `er2text_test10` (Ungrounded: 3 entities, 6 attributes)
> **Description (`test_cases/test10/description.txt`):** We want to create the database for the restoration operations carried out at a museum. Each work of art is identified by a progressive number and the name of the author who made it; we also know the year of realization and the current quotation of the value of the work. 
Restoration operations are identified by a unique code and are characterized by the name of the operation. Restoration operations can be consolidation or recomposition. For the recomposition you know the list of tools to be used. For consolidation operations you know the material to be used.
The materials used in the restoration operations are identified by a unique code and are characterized by the name and a description. For each material, the database stores the suppliers to whom the museum is addressed and the date of the last relative supply. Each supplier is identified by the VAT number and characterized by a telephone number and an email address (if available). Consider that each material can be supplied by multiple suppliers and that each supplier can provide multiple materials. 
In the databases you want to store the restoration operations carried out over time on each work of art. Consider that, on the same work of art, the same restoration operation can be carried out several times, on different dates, and that different restoration operations can be carried out on the same date. Also consider that the same restoration operation can be performed on several works of art on the same day, but only once a day for each work of art. The cost of restoration operations varies over time. You want to keep track of the cost assumed by each restoration operation in different time intervals (characterized by start date and end date).

- **Ungrounded Entities:** `TIME1`, `TIME2`, `ARTWORK`
- **Ungrounded Attributes:** `RESTORATION_OPERATION.CodR`, `RESTORATION_OPERATION.Nome`, `TIME1.DataI`, `TIME2.DateR`, `MATERIAL.CodM`, `SUPPLIER.Phone`
- **Exact missing spans / notes:** [blank]

### `er2text_test11` (Ungrounded: 3 entities, 5 attributes)
> **Description (`test_cases/test11/description.txt`):** You are requested to create a database for the management of a free-floating e-scooter sharing rental company working in the city of Torino. E-scooter are rented for short trips within the urban area.
●        Each e-scooter is identified by a unique code and it is characterized by the model and by the date of purchase by the company. For each scooter also its current geographical position (expressed as geographical coordinates) in the city area is available.
●        Company users are identified by a unique code. For each user also the name, surname and birthdate are known. In addition, a reference credit card number is available for each user.
●        Several membership fees are possible. Each membership fee is identified by a unique code and characterized by a name, a short description, the list of the necessary requirements, and the amount. For each user the corresponding membership fee is known.
●        We want to record in the database the list of users who rented each e-scooter on each date. Consider that (1) each user can rent different e-scooters on the same day and (2) the same e-scooter can be rented by more than one user on the same day.
●        We also want to record in the database the list of dates when each e-scooter has been out of order. For each date when the e-scooter was out of order a brief description of the reason is also stored.

- **Ungrounded Entities:** `E_SCOOTER`, `TIME1`, `TIME2`
- **Ungrounded Attributes:** `E_SCOOTER.ESCode`, `E_SCOOTER.Purchase_date`, `E_SCOOTER.geo_position`, `USER.UCode`, `MEMBERSHIP_FEE.MFCode`
- **Exact missing spans / notes:** [blank]

### `er2text_test12` (Ungrounded: 0 entities, 5 attributes)
> **Description (`test_cases/test12/description.txt`):** You are requested to design database for the management of a company specializing in online services such as movie rental, online music, video games. 

Each service is identified by a unique code and is characterized by its name and a textual description. The company offers packages for each service. Each package is uniquely identified by a progressive number within the reference service and is characterized by a name, the monthly subscription cost and a description of the contractual conditions. For each service, the company can offer multiple packages.  

Users of the services are characterized by their tax code, name, surname and telephone number. For business users, the VAT number and company name are also stored. 

It is requested to keep track of all the subscriptions that have been taken out over time by users for the different packages.  For each subscription, the user, the package, and the subscription period (start date and end date) are stored. Assume that the same user can subscribe to several packages, even at the same time.

- **Ungrounded Attributes:** `SERVICE.SID`, `USER.TaxID`, `USER.Email`, `PACKAGE.TermsConditions`, `PACKAGE.MonthlyCost`
- **Exact missing spans / notes:** [blank]

### `er2text_test13` (Ungrounded: 0 entities, 7 attributes)
> **Description (`test_cases/test13/description.txt`):** You are requested to database for an airline company. 
Airports are identified by the IATA code and characterized by the name and the place in which it is located (city and country). 

Flights are identified by a unique code and the date on which the flight is operated. Each flight is also characterized by the departure and arrival airport, the time of departure and the duration of the flight. 

You want to keep track of the available tickets for each flight. Within each flight, each ticket is identified by a unique seat number, and is characterized by class and cost. 

The company's staff is divided into cabin crew and ground staff. The staff is identified by a serial number; Name, surname, telephone number and the list of languages spoken are also known. 

For the cabin crew, the qualification is known (Flight Assist, Assistant Manager, Captain, etc.). 
For ground staff, it is required to keep track of all work shifts carried out, memorizing the date on which the shift was carried out, in which time slot (start time and end time) and at which airport. Please note that ground staff can only work one shift on the same date.

- **Ungrounded Attributes:** `STAFF.ID`, `STAFF.Phone`, `STAFF.Spoken_languages`, `AIRPORT.Location`, `FLIGHT.ID`, `FLIGHT.DepTime`, `FLIGHT.DepDate`
- **Exact missing spans / notes:** [blank]

---

## 3. Mendeley Binary Relationship-Existence Feasibility (730 Pairs)

- **Can it support a separate binary relationship-existence task?** **Yes.** All 730 pairs carry triple-annotated human votes (`Tag_FD/AS/MB`, `New_FD/AS/MB`) for binary `RELATION` (`135` broad / `43` strict) vs `NO_RELATION` (`595`), with `589` unanimous pairs and `141` disagreement pairs preserved.
- **Can sentence-level evidence be reliably recovered?** **Partially (`304 / 730` pairs = `41.6%`).**
  - `142` pairs co-occur in **1** user story; `162` pairs co-occur in **multiple** user stories (`214` have exact literal substring matches for both entities).
  - `426 / 730` (`58.4%`) pairs **never co-occur in the same user story** (cross-story pairs), so sentence-level `[E1]`/`[E2]` markers cannot be recovered for them.
- **Safe Usage Rule:** Keep Mendeley strictly separate from the 6-class Model 2 dataset. Only use it for (a) an auxiliary binary `RELATION` vs `NO_RELATION` existence classifier, or (b) adding the **`111` unanimous co-occurring `NO_RELATION` pairs** as negative examples after spot-check.

---

## 4. Dalpiaz RE24 License Investigation (`Material-RE24-main` — Quarantined)

- **Zenodo Record (`10.5281/zenodo.12740518`):** Web lookup confirms the Zenodo record for *"Deriving Domain Models from User Stories: Human vs. Machines"* is published under **Creative Commons Attribution 4.0 International (`CC BY 4.0`)**.
- **Quarantine Status:** Because no `LICENSE` file is bundled inside `data/raw/Material-RE24-main/` and `Camperplus`, `Planningpoker`, `Recycling` overlap with Mendeley, **`re24_quarantined_candidates.jsonl` remains quarantined** until attribution text and deduplication are manually approved.