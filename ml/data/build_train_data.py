"""Builds ml/data/train.jsonl: labeled recruiter emails for the status model.

IMPORTANT: this is SYNTHETIC data. Each email is an opener + a core sentence +
a closer, filled with random names, companies, roles and dates. Many core
sentences deliberately contain misleading words (a rejection that says
"offer", an offer that mentions "interview", an assessment that mentions the
interview round) so the model cannot just count keywords.

The held-out test set (ml/data/test.jsonl) is NOT generated: it is written by
hand with different wording. Real labeled emails would be better than either.

Usage:  python -m ml.data.build_train_data
The output is reproducible: the same seed always gives the same file.
"""

import json
import random
import sys
from pathlib import Path

OUT = Path(__file__).parent / "train.jsonl"

COMPANIES = [
    "Acme Robotics", "Globex", "Initech", "Umbrella Labs", "Hooli",
    "Soylent Systems", "Wayne Tech", "Stark Software", "Contoso", "Northwind",
    "Zenith Embedded", "Bluepeak Cloud", "Kestrel Analytics", "Orbit Labs",
]
ROLES = [
    "Backend Developer Intern", "Embedded Engineer", "DevOps Engineer",
    "Python Developer", "Data Analyst", "Firmware Engineer", "QA Engineer",
    "Cloud Support Associate", "Software Engineer Trainee", "IoT Developer",
]
NAMES = ["Hemakanth", "Priya", "Arjun", "Sneha", "Rahul", "Divya", "Kiran"]
RECRUITERS = ["Ananya", "Michael", "Sara", "Vikram", "Lena", "David", "Meera"]
PLATFORMS = ["HackerRank", "Codility", "TestGorilla", "HackerEarth", "an online portal"]
DATES = [
    "18 December 2026", "December 22, 2026", "5th January 2027", "2027-01-12",
    "Monday", "next Thursday", "30 December", "tomorrow at 11 AM",
]

OPENERS = [
    "Hi {name},", "Dear {name},", "Hello {name},", "Dear candidate,",
    "Hi there,", "Greetings from {company},", "Dear Applicant,",
    "Hello,", "{name}, hope you are doing well.", "",
]
CLOSERS = [
    "Regards, {recruiter}, {company}", "Best wishes, {recruiter}",
    "Thanks, {recruiter} from {company} Talent Team", "Sincerely, {company} Recruiting",
    "Warm regards, {recruiter}", "Thank you, {recruiter}", "", "",
]

CORES = {
    "Interview": [
        "We would like to invite you for an interview for the {role} position on {date}.",
        "Your profile has been shortlisted and we would like to schedule a technical interview with the engineering team.",
        "Thank you for completing the assessment. We would like to move you forward to the interview stage, so please share your availability.",
        "You have cleared the screening round. Your HR round is planned for {date} over video call.",
        "We enjoyed reading your application and would love to speak with you. Are you free for a 30 minute call this week?",
        "Please confirm your slot for the panel discussion on {date}. The meeting link will follow.",
        "Following the coding test, the hiring manager would like to meet you for a conversation about the {role} role.",
        "We are pleased to invite you to the final round of interviews at our office. Please bring a copy of your resume.",
        "Let us set up a time to talk. The recruiter will call you on {date} to discuss your experience.",
        "Your interview is confirmed for {date}. You will meet two members of the {company} team.",
        "The team was impressed with your resume and would like to arrange a video interview. Please reply with two convenient times.",
        "We would like to schedule a short introductory call with you before we decide on the next steps for the {role} opening.",
        "Congratulations on reaching the next round! Your technical discussion is set for {date}.",
        "Could you please let us know which day works for a one hour interview next week?",
        "This is a reminder that your interview with {company} takes place on {date}. Please join five minutes early.",
        "After reviewing your application, we would like to speak with you about the {role} position. Please pick a slot from the calendar link.",
    ],
    "Assessment": [
        "Please complete the online coding test on {platform} before {date}.",
        "As the next step, we would like you to complete a take-home project. It is due on {date}.",
        "You are invited to take an aptitude and logical reasoning test. The link is valid for 48 hours.",
        "Before we schedule any interviews, please finish the technical assessment sent to your email.",
        "Your application has moved to the screening test stage. The assessment takes about 60 minutes and must be completed by {date}.",
        "Please attempt the programming challenge on {platform}. Candidates who score well will be contacted for further rounds.",
        "We have shared a short case study for the {role} role. Submit your solution by {date}.",
        "Kindly complete the online evaluation using the link below. The test includes multiple choice and coding questions.",
        "To proceed with your application, you need to clear our written test. Details and the test link are attached.",
        "The next stage of our process is a skills assessment. You will have 90 minutes once you open the test.",
        "Please complete the pre-employment assessment on {platform}. This is required before the interview round.",
        "We would like you to solve two algorithm problems in an online editor within the next three days.",
        "Your assignment for the {role} position is attached. Please upload your completed work by {date}.",
        "Complete the personality and aptitude questionnaire so that we can continue with your candidacy.",
        "A coding round has been scheduled for you on {date}. Login credentials for the test are below.",
    ],
    "Offer": [
        "We are delighted to offer you the position of {role} at {company}. Please find the offer letter attached.",
        "Congratulations! After your interviews, the team has decided to extend an offer for the {role} role.",
        "Great news! We loved meeting you and would like you to join us as a {role}. Your start date would be {date}.",
        "Please find attached your appointment letter. Kindly sign and return it by {date} to accept the offer.",
        "We are happy to inform you that you have been selected for the {role} position. Your stipend and joining details are enclosed.",
        "Welcome to the team! Your joining date is {date}. Please complete the onboarding forms and send your documents.",
        "Following the final round, we are pleased to confirm your selection. The compensation details are in the attached letter.",
        "The hiring committee has approved your candidature and we would like to make you an offer. Please reply to accept.",
        "You have been chosen for the {role} role. Please confirm your acceptance by {date} so we can begin the paperwork.",
        "We are thrilled to extend a full-time offer after your internship. The details are in the letter below.",
        "Your offer of employment is ready. Please review the terms, sign the document and return a copy.",
        "On behalf of {company}, I am pleased to share that you are selected. HR will contact you about joining formalities.",
        "Congratulations on your selection as {role}! Kindly find the letter of intent attached.",
        "We would like you to become part of {company}. The offer package for the {role} position is attached for your review.",
        "It gives us great pleasure to welcome you. The enclosed letter confirms your place as {role}.",
    ],
    "Rejected": [
        "Unfortunately, we will not be moving forward with your application at this time.",
        "After careful consideration, we have decided to proceed with other candidates for the {role} position.",
        "Thank you for interviewing with us. We regret to inform you that we are unable to offer you the role.",
        "We appreciate your interest in {company}, but your profile does not match our requirements for this opening.",
        "We enjoyed meeting you, however the team has chosen to continue with another applicant.",
        "Regrettably, you have not been shortlisted for the next round. We wish you the best in your search.",
        "The position has been filled and we will not be able to take your application further.",
        "Despite your strong background, we are not able to offer you the {role} job. We will keep your resume on file.",
        "We are sorry to let you know that your candidature was not successful this time.",
        "After reviewing all the assessments, we decided not to progress your application. Thank you for the time you invested.",
        "Thank you for attending the interview. Unfortunately the selection committee did not approve your application.",
        "We received many strong applications and regret that we cannot move you to the interview stage.",
        "This is to inform you that we have closed the {role} requisition and you were not selected.",
        "Your application was not selected to move forward. We encourage you to apply again in the future.",
        "We have decided not to pursue your application further. Please do not hesitate to apply for other roles.",
    ],
    "Other": [
        "Thank you for applying to {company}. We have received your application and will get back to you if there is a match.",
        "This is an automated confirmation that your application for {role} was submitted successfully.",
        "Here are 12 new jobs that match your profile, including {role} openings near you.",
        "Join our free webinar on how to crack campus placements and build a standout resume on {date}.",
        "Please update your profile and upload your latest resume to keep your account active.",
        "Our weekly newsletter: five tips to improve your LinkedIn headline and three trending skills this month.",
        "I am out of the office until {date} with limited access to email. For urgent matters please contact the HR desk.",
        "Your application is under review. This can take up to four weeks, and we appreciate your patience.",
        "We are hiring! Refer a friend to {company} and earn a referral bonus.",
        "Thanks for reaching out. We have received your message and will respond in due course.",
        "Could you please send a copy of your latest transcript and a government ID so we can keep your file complete?",
        "Reminder: your account password will expire soon. Click the link to reset it.",
        "Your application status has not changed. We will notify you as soon as there is an update.",
        "We noticed you started an application for {role} but did not finish. Complete it before the deadline.",
        "Our company has released a new careers page. Explore teams, benefits and life at {company}.",
        "You are receiving this email because you subscribed to job alerts. Manage your preferences or unsubscribe below.",
        "Thank you for your interest. Please note that our hiring for {role} begins next quarter and applications will open then.",
        "Happy holidays from everyone at {company}. Our offices will be closed from {date}.",
        "Take a short survey about your candidate experience and help us improve our hiring process.",
        "Complete your profile to get discovered by recruiters. Add your skills, projects and certifications.",
    ],
}

HELD_OUT_PER_CLASS = 3  # core sentences kept for validation only
SAMPLES_PER_CLASS = 90


def build(seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows = []

    for label, cores in CORES.items():
        held_out = set(range(len(cores) - HELD_OUT_PER_CLASS, len(cores)))
        for number in range(SAMPLES_PER_CLASS):
            index = number % len(cores)
            slots = {
                "name": rng.choice(NAMES), "company": rng.choice(COMPANIES),
                "role": rng.choice(ROLES), "recruiter": rng.choice(RECRUITERS),
                "platform": rng.choice(PLATFORMS), "date": rng.choice(DATES),
            }
            parts = [
                rng.choice(OPENERS), cores[index], rng.choice(CLOSERS),
            ]
            text = " ".join(
                part.format(**slots) for part in parts if part
            ).strip()
            rows.append({
                "text": text,
                "label": label,
                # Emails built from the same core sentence share a group, so
                # the group can be kept out of training for validation.
                "group": f"{label}-{index}",
                "validation_only": index in held_out,
            })

    rng.shuffle(rows)
    return rows


def main() -> int:
    rows = build()
    with OUT.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} emails to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
