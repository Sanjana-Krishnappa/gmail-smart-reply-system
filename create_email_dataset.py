
import pandas as pd
from pathlib import Path

# --------------------------------
# STEP 1: Set the file location
# --------------------------------

BASE_DIR = Path(__file__).resolve().parent

EMAIL_FOLDER = BASE_DIR / "email_dataset"
EMAIL_FOLDER.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = EMAIL_FOLDER / "email_pairs.csv"


# --------------------------------
# STEP 2: Prepare email and reply pairs
# --------------------------------

email_pairs = [

    # Project and work-related emails
    ("Can you send me the project report?",
     "Sure, I will send it shortly."),

    ("Please share the project presentation.",
     "Certainly, I will share the presentation."),

    ("Have you completed the assigned task?",
     "Yes, I have completed the task."),

    ("Can you update me on the project progress?",
     "Sure, I will share the latest progress."),

    ("Please send the project files.",
     "Of course, I will send the files shortly."),

    ("Can you review my project work?",
     "Sure, I will review it and share my feedback."),

    ("When will the project be completed?",
     "I expect to complete it by the given deadline."),

    ("Please share the latest project updates.",
     "Certainly, I will send you the latest updates."),

    # Meeting-related emails
    ("Are you available for a meeting tomorrow?",
     "Yes, tomorrow works for me."),

    ("Can we reschedule today's meeting?",
     "Of course, please let me know your preferred time."),

    ("Please confirm your attendance for the meeting.",
     "Yes, I confirm my attendance."),

    ("The meeting has been postponed.",
     "Thank you for informing me."),

    ("Can we have a meeting this afternoon?",
     "Sure, I am available this afternoon."),

    ("Please share the meeting link.",
     "Certainly, I will share the meeting link."),

    # Document and attachment emails
    ("I have attached the required document.",
     "Thank you, I have received the document."),

    ("Could you send me the required documents?",
     "Sure, I will send them shortly."),

    ("Did you receive my attachment?",
     "Yes, I have received the attachment."),

    ("The document needs some corrections.",
     "Thank you for letting me know. I will make the corrections."),

    ("Please check the attached file.",
     "Sure, I will check the file."),

    # General professional communication
    ("Thank you for your help.",
     "You're welcome. Happy to help."),

    ("Sorry for the late response.",
     "No problem, thank you for getting back to me."),

    ("Could you please explain this topic?",
     "Certainly, I will explain it to you."),

    ("Please let me know when you are available.",
     "I am available tomorrow afternoon."),

    ("Thank you for the information.",
     "You're welcome. Let me know if you need anything else."),

    ("I appreciate your support.",
     "You're most welcome. Glad I could help."),

    ("Can you clarify this point?",
     "Of course, I will clarify it for you."),

    ("Please let me know if you need anything.",
     "Thank you, I will let you know."),

    # Deadline and task-related emails
    ("Can you submit the assignment today?",
     "Yes, I will submit it today."),

    ("The deadline is tomorrow.",
     "Thank you for the reminder."),

    ("I need more time to complete the task.",
     "That's fine. Please let me know your expected completion time."),

    ("Please complete the work by Friday.",
     "Sure, I will complete it by Friday."),

    # Scheduling and availability
    ("Can we discuss this next week?",
     "Sure, let me know a convenient time."),

    ("I am unable to attend today's meeting.",
     "No problem. I will share the meeting updates with you."),

    ("Are you free this evening?",
     "Yes, I am available this evening."),

    # Feedback and confirmation
    ("Please review the changes I made.",
     "Sure, I will review the changes."),

    ("Your work looks good.",
     "Thank you for your feedback."),

    ("Can you confirm whether you received my email?",
     "Yes, I have received your email."),

    ("Please check and get back to me.",
     "Sure, I will check and get back to you."),

    ("Everything is ready for the presentation.",
     "Great, thank you for the update."),

    ("Let me know if you have any questions.",
     "Thank you, I will reach out if I have any questions.")

]


# --------------------------------
# STEP 3: Create DataFrame
# --------------------------------

df = pd.DataFrame(
    email_pairs,
    columns=["input", "reply"]
)


# --------------------------------
# STEP 4: Remove duplicate pairs
# --------------------------------

df.drop_duplicates(inplace=True)


# --------------------------------
# STEP 5: Save CSV file
# --------------------------------

df.to_csv(OUTPUT_PATH, index=False)

print("Email dataset created successfully!")
print("Total email pairs:", len(df))
print("Saved location:", OUTPUT_PATH)

print("\nFirst five email examples:")
print(df.head())
