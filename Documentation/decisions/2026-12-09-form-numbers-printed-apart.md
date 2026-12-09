# Form numbers printed apart: found on the form's own pages

- **Date:** 2026-12-09
- **Decided by:** the user ("go, fix cause 7", cause 7 of the batch 1 perfect-answer check: a coverage's form
  numbers lost where the forms list is read by another window)
- **Where it is written:** `data_pipeline/dataset_builder/policy_windows.py` (`printed_pages_in`, `PrintedPages`,
  `PrintedPages.form`, `_form_pages`, `_printed_here`, `_with_printed_form_number`), IMPL-05,
  `tests/test_form_numbers_printed_apart.py`

## The decision

A form number is found on a page where the page's printed pieces, in a row, spell it whole. A match starts and ends
at a piece, never inside a longer one: "8-E-3560 Ed. 06-2020" prints "8E3560", and "BP 04 36 07 07" prints
"BP0436", but "LS 50" does not print "LS5". A number of digits alone, or one shorter than 3 characters, is still looked
up as words only.

The match is used where training decides which window teaches a form number:
- a coverage's `form_refs`, taught on the windows whose pages print them;
- a forms row's number, given to the row's piece on the form's own page.

The check of printed values that serving and scoring use (`common.grounding`) is unchanged.

## Why

A form's own pages print its number in their own way, most often in the footer or header. The answer key writes it
the way the forms list does. Matched as words, the number was found on the forms list alone:

- **Coverages:** Utica National's Debris Removal is granted by 8E3560. Page 21 is that endorsement and prints
  "8-E-3560", but the window reading page 21 was taught the coverage without its form. In the batch 1 digital
  policies, 99 of the 355 form references not found on their coverage's pages are found there now.
- **Forms rows:** a form's page shows its title or edition. Its number was given to that piece only where the
  page printed it the forms list's way. Without the number, the piece stayed a half-row the merge could not place.
  Markel WC (forms list errors 59 -> 1) and CNA package (28 -> 0) were these.

Measured on the real PDF text of every delivered policy that has text (855 of the batch 1 and cycle 3 preview
policies; scanned ones have no text on the laptop and are not in this measure), on the pushed code (a6344b7) and on
this change, mean per policy:

| Data | Line | Policies | Before | After | Below 0.95, before -> after | Better | Worse |
|---|---|---|---|---|---|---|---|
| batch 1 | auto | 29 | 0.9730 | 0.9728 | 5 -> 5 | 0 | 1 |
| batch 1 | boppr | 47 | 0.9839 | 0.9852 | 4 -> 4 | 4 | 0 |
| batch 1 | builders_risk | 5 | 0.9211 | 0.9948 | 4 -> 0 | 4 | 0 |
| batch 1 | commercial_package | 138 | 0.9834 | 0.9853 | 24 -> 20 | 6 | 1 |
| batch 1 | gl | 47 | 0.9973 | 0.9978 | 0 -> 0 | 4 | 0 |
| batch 1 | pl | 9 | 0.9833 | 1.0000 | 1 -> 0 | 1 | 0 |
| batch 1 | property | 3 | 0.8926 | 0.8948 | 1 -> 1 | 1 | 0 |
| batch 1 | wc | 9 | 0.8825 | 0.9300 | 7 -> 5 | 2 | 0 |
| cycle 3 preview | bopgl | 88 | 0.9859 | 0.9869 | 10 -> 10 | 22 | 0 |
| cycle 3 preview | gl | 386 | 0.9911 | 0.9917 | 3 -> 3 | 34 | 0 |
| cycle 3 preview | wc | 23 | 0.8417 | 0.9486 | 23 -> 12 | 22 | 0 |

In all: 100 better, 2 worse, 753 the same; mean 0.9828 -> 0.9876. The measure that stands in the answer key's
citations for the page text (the earlier decisions' tables) does not use this lookup and is unchanged.

**The two policies worse:**
- **Merchants auto policy (0.9939 -> 0.9879).** Page 7 prints "MU 7653 (0717)", the declarations form. The answer key
  also cites the policy jacket's (MU7370) edition 07/17 on page 7, which does not print that form. Page 7's
  declarations piece now has its number, so the jacket's lone 07/17 fits two forms of that edition and stays a
  half-row. This is the answer key's to fix.
- **Utica First package renewal_01 (0.9486 -> 0.9418).** The forms list on page 7 prints CP132 twice, and the answer
  key has two rows alike in every field. The merge holds rows alike as one (decision 2026-12-08, the last five batch 1
  policies, options refused). Before, a piece with no number stood in for the second row by chance.

## Not fixed by this

Of the 355 references, 246 are printed only on the forms list. The answer key links them to their coverage by the
form's title or by knowing the endorsement ("BP0456 Utility Services - Direct Damage" on the list, a coverage of
that name on page 96). No page prints the link, so no window can be taught it. Linking them by title after the merge,
or a labelling rule for them, is open for the user.

## What would reopen it

- A form number found in pieces on a page that does not print that form (a run of short pieces spelling it by
  chance).
- The Merchants citation fixed and the policy still worse.
