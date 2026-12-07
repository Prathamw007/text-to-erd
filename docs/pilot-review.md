# Pilot Dataset Review (10 Examples)

All 10 records are marked `source_type: "synthetic_draft"` and `annotation_status: "draft_unverified"` pending human review.

## pilot_001 — University
**Original Paragraph:** A university has many departments, and each department has a name and building. Each department offers multiple courses with a unique course code, title, and credits. A department also has many students, where each student has a full name, email, and records a phone number. Students enroll in many courses, and each course can have many students.

**Identified Entities:**
- `ent_1` **university** (`canonical_hint`: `university`): `university` (S0)
- `ent_2` **department** (`canonical_hint`: `department`): `departments` (S0), `department` (S0), `department` (S1), `department` (S2)
- `ent_3` **course** (`canonical_hint`: `course`): `courses` (S1), `courses` (S3), `course` (S3)
- `ent_4` **student** (`canonical_hint`: `student`): `students` (S2), `student` (S2), `Students` (S3), `students` (S3)

**Identified Attributes & Ownership:**
- `attr_1` `name` (S0) -> `ent_2` (department)
- `attr_2` `building` (S0) -> `ent_2` (department)
- `attr_3` `course code` (S1) *(identifier hint)* -> `ent_3` (course)
- `attr_4` `title` (S1) -> `ent_3` (course)
- `attr_5` `credits` (S1) -> `ent_3` (course)
- `attr_6` `full name` (S2) -> `ent_4` (student)
- `attr_7` `email` (S2) -> `ent_4` (student)
- `attr_8` `phone number` (S2) -> `ent_4` (student)

**Remaining Ambiguities:** None

**Important Linguistic Cases:** `repeated_entity_mentions`, `plural_nouns`

## pilot_002 — Hospital
**Original Paragraph:** A hospital employs many doctors, and each doctor belongs to one medical department. Each doctor has a full name, specialty, and unique license number. Patients register with a patient ID, date of birth, and insurance number. A patient can book multiple appointments with doctors, and each appointment has an appointment date and notes.

**Identified Entities:**
- `ent_1` **hospital** (`canonical_hint`: `hospital`): `hospital` (S0)
- `ent_2` **doctor** (`canonical_hint`: `doctor`): `doctors` (S0), `doctor` (S0), `doctor` (S1), `doctors` (S3)
- `ent_3` **medical department** (`canonical_hint`: `medical department`): `medical department` (S0)
- `ent_4` **patient** (`canonical_hint`: `patient`): `Patients` (S2), `patient` (S3)
- `ent_5` **appointment** (`canonical_hint`: `appointment`): `appointments` (S3), `appointment` (S3)

**Identified Attributes & Ownership:**
- `attr_1` `full name` (S1) -> `ent_2` (doctor)
- `attr_2` `specialty` (S1) -> `ent_2` (doctor)
- `attr_3` `license number` (S1) *(identifier hint)* -> `ent_2` (doctor)
- `attr_4` `patient ID` (S2) *(identifier hint)* -> `ent_4` (patient)
- `attr_5` `date of birth` (S2) -> `ent_4` (patient)
- `attr_6` `insurance number` (S2) *(identifier hint)* -> `ent_4` (patient)
- `attr_7` `appointment date` (S3) -> `ent_5` (appointment)
- `attr_8` `notes` (S3) -> `ent_5` (appointment)

**Remaining Ambiguities:** None

**Important Linguistic Cases:** `repeated_entity_mentions`, `plural_nouns`, `multiword_attributes`

## pilot_003 — E-Commerce
**Original Paragraph:** Customers create accounts with a unique email and shipping address. A customer can place many orders, where each order records an order date and total amount. Each order contains one or more order items, and each order item references a product with a quantity and unit price. Every product has a SKU, product name, and stock level.

**Identified Entities:**
- `ent_1` **customer** (`canonical_hint`: `customer`): `Customers` (S0), `customer` (S1)
- `ent_2` **account** (`canonical_hint`: `account`): `accounts` (S0)
- `ent_3` **order** (`canonical_hint`: `order`): `orders` (S1), `order` (S1), `order` (S2)
- `ent_4` **order item** (`canonical_hint`: `order item`): `order items` (S2), `order item` (S2)
- `ent_5` **product** (`canonical_hint`: `product`): `product` (S2), `product` (S3)

**Identified Attributes & Ownership:**
- `attr_1` `email` (S0) *(identifier hint)* -> **AMBIGUOUS** (`candidates`: `ent_1` (customer), `ent_2` (account))
- `attr_2` `shipping address` (S0) -> **AMBIGUOUS** (`candidates`: `ent_1` (customer), `ent_2` (account))
- `attr_3` `order date` (S1) -> `ent_3` (order)
- `attr_4` `total amount` (S1) -> `ent_3` (order)
- `attr_5` `quantity` (S2) -> `ent_4` (order item)
- `attr_6` `unit price` (S2) -> `ent_4` (order item)
- `attr_7` `SKU` (S3) *(identifier hint)* -> `ent_5` (product)
- `attr_8` `product name` (S3) -> `ent_5` (product)
- `attr_9` `stock level` (S3) -> `ent_5` (product)

**Remaining Ambiguities:**
- `amb_1` (`attr_1`): Unclear whether 'email' is stored on Customer or Account. *(evidence: `Customers create accounts with a unique email`)*
- `amb_2` (`attr_2`): Unclear whether 'shipping address' is stored on Customer or Account. *(evidence: `and shipping address`)*

**Important Linguistic Cases:** `similar_entity_names`, `repeated_entity_mentions`, `plural_nouns`, `ambiguous_attribute`

## pilot_004 — Banking
**Original Paragraph:** A bank operates multiple branches, and each branch has a branch code and city. Account holders open bank accounts at a branch, where each account holder has a full name and tax ID. Every bank account has an account number, account type, and current balance. An account can have many transactions, and each transaction records an amount, timestamp, and transaction type.

**Identified Entities:**
- `ent_1` **bank** (`canonical_hint`: `bank`): `bank` (S0)
- `ent_2` **branch** (`canonical_hint`: `branch`): `branches` (S0), `branch` (S0), `branch` (S1)
- `ent_3` **account holder** (`canonical_hint`: `account holder`): `Account holders` (S1), `account holder` (S1)
- `ent_4` **bank account** (`canonical_hint`: `bank account`): `bank accounts` (S1), `bank account` (S2), `account` (S3)
- `ent_5` **transaction** (`canonical_hint`: `transaction`): `transactions` (S3), `transaction` (S3)

**Identified Attributes & Ownership:**
- `attr_1` `branch code` (S0) *(identifier hint)* -> `ent_2` (branch)
- `attr_2` `city` (S0) -> `ent_2` (branch)
- `attr_3` `full name` (S1) -> `ent_3` (account holder)
- `attr_4` `tax ID` (S1) *(identifier hint)* -> `ent_3` (account holder)
- `attr_5` `account number` (S2) *(identifier hint)* -> `ent_4` (bank account)
- `attr_6` `account type` (S2) -> `ent_4` (bank account)
- `attr_7` `current balance` (S2) -> `ent_4` (bank account)
- `attr_8` `amount` (S3) -> `ent_5` (transaction)
- `attr_9` `timestamp` (S3) -> `ent_5` (transaction)
- `attr_10` `transaction type` (S3) -> `ent_5` (transaction)

**Remaining Ambiguities:** None

**Important Linguistic Cases:** `similar_entity_names`, `repeated_entity_mentions`, `plural_nouns`

## pilot_005 — Library
**Original Paragraph:** A library tracks books by ISBN, title, and publication year. Each book can have multiple physical book copies, and every book copy has a unique barcode and shelf location. Members borrow book copies through loans, where each member has a membership number and full name. Each loan records a checkout date, due date, and return date.

**Identified Entities:**
- `ent_1` **library** (`canonical_hint`: `library`): `library` (S0)
- `ent_2` **book** (`canonical_hint`: `book`): `books` (S0), `book` (S1)
- `ent_3` **book copy** (`canonical_hint`: `book copy`): `book copies` (S1), `book copy` (S1), `book copies` (S2)
- `ent_4` **member** (`canonical_hint`: `member`): `Members` (S2), `member` (S2)
- `ent_5` **loan** (`canonical_hint`: `loan`): `loans` (S2), `loan` (S3)

**Identified Attributes & Ownership:**
- `attr_1` `ISBN` (S0) *(identifier hint)* -> `ent_2` (book)
- `attr_2` `title` (S0) -> `ent_2` (book)
- `attr_3` `publication year` (S0) -> `ent_2` (book)
- `attr_4` `barcode` (S1) *(identifier hint)* -> `ent_3` (book copy)
- `attr_5` `shelf location` (S1) -> `ent_3` (book copy)
- `attr_6` `membership number` (S2) *(identifier hint)* -> `ent_4` (member)
- `attr_7` `full name` (S2) -> `ent_4` (member)
- `attr_8` `checkout date` (S3) -> `ent_5` (loan)
- `attr_9` `due date` (S3) -> `ent_5` (loan)
- `attr_10` `return date` (S3) -> `ent_5` (loan)

**Remaining Ambiguities:** None

**Important Linguistic Cases:** `similar_entity_names`, `repeated_entity_mentions`, `plural_nouns`

## pilot_006 — Booking
**Original Paragraph:** A hotel manages multiple room types, and each room type has a type name, capacity, and nightly rate. Each room belongs to one room type and has a unique room number and floor. Guests make bookings for rooms, where each guest provides a passport number and email. A booking includes a check-in date, check-out date, and booking status.

**Identified Entities:**
- `ent_1` **hotel** (`canonical_hint`: `hotel`): `hotel` (S0)
- `ent_2` **room type** (`canonical_hint`: `room type`): `room types` (S0), `room type` (S0), `room type` (S1)
- `ent_3` **room** (`canonical_hint`: `room`): `room` (S1), `rooms` (S2)
- `ent_4` **guest** (`canonical_hint`: `guest`): `Guests` (S2), `guest` (S2)
- `ent_5` **booking** (`canonical_hint`: `booking`): `bookings` (S2), `booking` (S3)

**Identified Attributes & Ownership:**
- `attr_1` `type name` (S0) -> `ent_2` (room type)
- `attr_2` `capacity` (S0) -> `ent_2` (room type)
- `attr_3` `nightly rate` (S0) -> `ent_2` (room type)
- `attr_4` `room number` (S1) *(identifier hint)* -> `ent_3` (room)
- `attr_5` `floor` (S1) -> `ent_3` (room)
- `attr_6` `passport number` (S2) *(identifier hint)* -> `ent_4` (guest)
- `attr_7` `email` (S2) -> `ent_4` (guest)
- `attr_8` `check-in date` (S3) -> `ent_5` (booking)
- `attr_9` `check-out date` (S3) -> `ent_5` (booking)
- `attr_10` `booking status` (S3) -> `ent_5` (booking)

**Remaining Ambiguities:** None

**Important Linguistic Cases:** `similar_entity_names`, `repeated_entity_mentions`, `plural_nouns`, `hyphenated_attributes`

## pilot_007 — Booking
**Original Paragraph:** Airlines schedule flights between airports, where each airport has an airport code and city. Every flight has a flight number and departure time. Passengers purchase tickets for flights, and each ticket has a seat number, price, and status. Each passenger has a full name and date of birth.

**Identified Entities:**
- `ent_1` **airline** (`canonical_hint`: `airline`): `Airlines` (S0)
- `ent_2` **flight** (`canonical_hint`: `flight`): `flights` (S0), `flight` (S1), `flights` (S2)
- `ent_3` **airport** (`canonical_hint`: `airport`): `airports` (S0), `airport` (S0)
- `ent_4` **passenger** (`canonical_hint`: `passenger`): `Passengers` (S2), `passenger` (S3)
- `ent_5` **ticket** (`canonical_hint`: `ticket`): `tickets` (S2), `ticket` (S2)

**Identified Attributes & Ownership:**
- `attr_1` `airport code` (S0) *(identifier hint)* -> `ent_3` (airport)
- `attr_2` `city` (S0) -> `ent_3` (airport)
- `attr_3` `flight number` (S1) *(identifier hint)* -> `ent_2` (flight)
- `attr_4` `departure time` (S1) -> `ent_2` (flight)
- `attr_5` `seat number` (S2) -> `ent_5` (ticket)
- `attr_6` `price` (S2) -> `ent_5` (ticket)
- `attr_7` `status` (S2) -> `ent_5` (ticket)
- `attr_8` `full name` (S3) -> `ent_4` (passenger)
- `attr_9` `date of birth` (S3) -> `ent_4` (passenger)

**Remaining Ambiguities:** None

**Important Linguistic Cases:** `plural_nouns`, `repeated_entity_mentions`

## pilot_008 — University
**Original Paragraph:** Professors lead research groups within a university, and each professor has an employee ID and rank. A research group can win multiple grants, where each grant has a grant number, funding amount, and start date. Researchers in a research group author publications, and each publication has a DOI and title.

**Identified Entities:**
- `ent_1` **professor** (`canonical_hint`: `professor`): `Professors` (S0), `professor` (S0)
- `ent_2` **research group** (`canonical_hint`: `research group`): `research groups` (S0), `research group` (S1), `research group` (S2)
- `ent_3` **university** (`canonical_hint`: `university`): `university` (S0)
- `ent_4` **grant** (`canonical_hint`: `grant`): `grants` (S1), `grant` (S1)
- `ent_5` **researcher** (`canonical_hint`: `researcher`): `Researchers` (S2)
- `ent_6` **publication** (`canonical_hint`: `publication`): `publications` (S2), `publication` (S2)

**Identified Attributes & Ownership:**
- `attr_1` `employee ID` (S0) *(identifier hint)* -> `ent_1` (professor)
- `attr_2` `rank` (S0) -> `ent_1` (professor)
- `attr_3` `grant number` (S1) *(identifier hint)* -> `ent_4` (grant)
- `attr_4` `funding amount` (S1) -> `ent_4` (grant)
- `attr_5` `start date` (S1) -> `ent_4` (grant)
- `attr_6` `DOI` (S2) *(identifier hint)* -> `ent_6` (publication)
- `attr_7` `title` (S2) -> `ent_6` (publication)

**Remaining Ambiguities:** None

**Important Linguistic Cases:** `repeated_entity_mentions`, `plural_nouns`

## pilot_009 — Hospital
**Original Paragraph:** Pharmacists fulfill prescriptions for patients at a clinic. Each prescription has a prescription ID and issue date. A prescription lists one or more medications, and each medication has a drug code, generic name, and dosage. Every pharmacist has a license number and full name.

**Identified Entities:**
- `ent_1` **pharmacist** (`canonical_hint`: `pharmacist`): `Pharmacists` (S0), `pharmacist` (S3)
- `ent_2` **prescription** (`canonical_hint`: `prescription`): `prescriptions` (S0), `prescription` (S1), `prescription` (S2)
- `ent_3` **patient** (`canonical_hint`: `patient`): `patients` (S0)
- `ent_4` **clinic** (`canonical_hint`: `clinic`): `clinic` (S0)
- `ent_5` **medication** (`canonical_hint`: `medication`): `medications` (S2), `medication` (S2)

**Identified Attributes & Ownership:**
- `attr_1` `prescription ID` (S1) *(identifier hint)* -> `ent_2` (prescription)
- `attr_2` `issue date` (S1) -> `ent_2` (prescription)
- `attr_3` `drug code` (S2) *(identifier hint)* -> `ent_5` (medication)
- `attr_4` `generic name` (S2) -> `ent_5` (medication)
- `attr_5` `dosage` (S2) -> `ent_5` (medication)
- `attr_6` `license number` (S3) *(identifier hint)* -> `ent_1` (pharmacist)
- `attr_7` `full name` (S3) -> `ent_1` (pharmacist)

**Remaining Ambiguities:** None

**Important Linguistic Cases:** `repeated_entity_mentions`, `plural_nouns`

## pilot_010 — E-Commerce
**Original Paragraph:** Sellers register stores on an online marketplace, where each seller has a seller ID and business name. Each store lists many products, and each product has a product title and price. Buyers write reviews for products, where each review includes a rating, comment, and created date.

**Identified Entities:**
- `ent_1` **seller** (`canonical_hint`: `seller`): `Sellers` (S0), `seller` (S0)
- `ent_2` **store** (`canonical_hint`: `store`): `stores` (S0), `store` (S1)
- `ent_3` **marketplace** (`canonical_hint`: `marketplace`): `marketplace` (S0)
- `ent_4` **product** (`canonical_hint`: `product`): `products` (S1), `product` (S1), `products` (S2)
- `ent_5` **buyer** (`canonical_hint`: `buyer`): `Buyers` (S2)
- `ent_6` **review** (`canonical_hint`: `review`): `reviews` (S2), `review` (S2)

**Identified Attributes & Ownership:**
- `attr_1` `seller ID` (S0) *(identifier hint)* -> `ent_1` (seller)
- `attr_2` `business name` (S0) -> `ent_1` (seller)
- `attr_3` `product title` (S1) -> `ent_4` (product)
- `attr_4` `price` (S1) -> `ent_4` (product)
- `attr_5` `rating` (S2) -> `ent_6` (review)
- `attr_6` `comment` (S2) -> `ent_6` (review)
- `attr_7` `created date` (S2) -> `ent_6` (review)

**Remaining Ambiguities:** None

**Important Linguistic Cases:** `repeated_entity_mentions`, `plural_nouns`
