import pandas as pd
import random

# Configuration
NUM_SAMPLES = 150
OUTPUT_FILE = "synthetic_dataset.csv"

# Define Target Roles and their core tech stacks
ROLES = {
    "Data Scientist": ["Python", "Machine Learning", "TensorFlow", "Pandas", "SQL", "Scikit-Learn", "Deep Learning", "NLP"],
    "Backend Engineer": ["Java", "Spring Boot", "Microservices", "PostgreSQL", "AWS", "Docker", "REST API", "Hibernate"],
    "Frontend Developer": ["JavaScript", "React", "HTML", "CSS", "TypeScript", "Redux", "Tailwind", "Next.js"],
    "DevOps Engineer": ["Docker", "Kubernetes", "Jenkins", "AWS", "Terraform", "CI/CD", "Linux", "Bash"]
}

# Filler text for realistic noise
JD_FILLERS = [
    "We are looking for a highly motivated individual.",
    "Must be a team player with excellent communication skills.",
    "Experience in agile environments is a plus.",
    "Ability to work in a fast-paced startup environment.",
    "Strong problem-solving skills and critical thinking.",
    "Join our dynamic team to build scalable applications."
]

RESUME_FILLERS = [
    "Developed and deployed scalable applications.",
    "Collaborated with cross-functional teams to deliver projects on time.",
    "Led a small team of junior developers.",
    "Improved system performance by optimizing code.",
    "Passionate about learning new technologies.",
    "Strong background in software engineering principles.",
    "Demonstrated ability to work independently and manage time effectively.",
    "Conducted code reviews and mentored peers."
]

def generate_job_description(role, required_skills):
    # Randomly pick 4-6 skills from the required list
    selected_skills = random.sample(required_skills, k=random.randint(4, 6))
    fillers = random.sample(JD_FILLERS, k=2)
    jd = f"Role: {role}. {fillers[0]} Required Skills: {', '.join(selected_skills)}. {fillers[1]}"
    return jd, selected_skills

def generate_resume(target_role, label, all_roles):
    # If Match (1), pick skills primarily from the target role
    # If No Match (0), pick skills from a completely different role
    
    if label == 1:
        pool = all_roles[target_role]
        # Resume has 3-6 skills from the target pool
        resume_skills = random.sample(pool, k=random.randint(3, 6))
    else:
        other_roles = [r for r in all_roles.keys() if r != target_role]
        wrong_role = random.choice(other_roles)
        pool = all_roles[wrong_role]
        # Resume has skills completely unrelated to the JD
        resume_skills = random.sample(pool, k=random.randint(3, 6))
        
    fillers = random.sample(RESUME_FILLERS, k=3)
    resume = f"Experienced professional. {fillers[0]} Technical Skills: {', '.join(resume_skills)}. {fillers[1]} {fillers[2]}"
    
    return resume

def generate_dataset():
    data = []
    
    # We want roughly 50% match, 50% no match
    for i in range(NUM_SAMPLES):
        role = random.choice(list(ROLES.keys()))
        label = 1 if i % 2 == 0 else 0  # 1 for Match, 0 for No Match
        
        jd, req_skills = generate_job_description(role, ROLES[role])
        resume = generate_resume(role, label, ROLES)
        
        data.append({
            "Job_Description": jd,
            "Resume_Text": resume,
            "Label": label,
            "Target_Role": role
        })
        
    df = pd.DataFrame(data)
    # Shuffle the dataset
    df = df.sample(frac=1).reset_index(drop=True)
    
    df.to_csv(OUTPUT_FILE, index=False, encoding='utf-8')
    print(f"Successfully generated {NUM_SAMPLES} labeled resume-job pairs and saved to '{OUTPUT_FILE}'")

if __name__ == "__main__":
    generate_dataset()
