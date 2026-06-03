import Navbar from "@/components/Navbar";
import { BookOpen, Users, Target } from "lucide-react";

const sections = [
  {
    icon: Target,
    title: "Our Mission",
    content:
      "Synergistic AI aims to make health information accessible and understandable. By leveraging evidence-based medical knowledge, we help users gain a better understanding of conditions like diabetes, hypertension, and cholesterol disorders.",
  },
  {
    icon: BookOpen,
    title: "How It Works",
    content:
      "Our AI consultation system analyzes your symptoms and questions against a curated knowledge base of medical literature. It provides structured, easy-to-understand responses with actionable recommendations — all backed by established clinical guidelines.",
  },
  {
    icon: Users,
    title: "The Team",
    content:
      "Synergistic AI is developed as a capstone project by a dedicated team of students combining expertise in artificial intelligence, healthcare informatics, and user experience design to create a meaningful health technology solution.",
  },
];

const About = () => (
  <div className="min-h-screen flex flex-col">
    <Navbar />
    <div className="container max-w-3xl py-16 space-y-12">
      <div className="text-center space-y-4">
        <h1 className="font-heading text-3xl md:text-4xl font-extrabold">
          About <span className="text-gradient">Synergistic AI</span>
        </h1>
        <p className="text-muted-foreground max-w-lg mx-auto leading-relaxed">
          An AI-powered health consultation platform built to help you
          understand diabetes, hypertension, and cholesterol.
        </p>
      </div>

      <div className="space-y-8">
        {sections.map((s) => (
          <div key={s.title} className="bg-card border rounded-2xl p-6 shadow-sm">
            <div className="flex items-center gap-3 mb-3">
              <div className="w-10 h-10 rounded-xl bg-accent flex items-center justify-center">
                <s.icon className="h-5 w-5 text-primary" />
              </div>
              <h2 className="font-heading text-lg font-bold">{s.title}</h2>
            </div>
            <p className="text-sm text-muted-foreground leading-relaxed">{s.content}</p>
          </div>
        ))}
      </div>
    </div>

    <footer className="border-t py-6 mt-auto">
      <div className="container text-center text-sm text-muted-foreground">
        © 2026 Synergistic AI — Capstone Project. All rights reserved.
      </div>
    </footer>
  </div>
);

export default About;
