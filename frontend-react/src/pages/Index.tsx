import { Link } from "react-router-dom";
import Navbar from "@/components/Navbar";
import heroImg from "@/assets/hero-illustration.png";
import { Activity, Droplets, Heart, ArrowRight, Shield } from "lucide-react";

const features = [
  {
    icon: Activity,
    title: "Diabetes",
    desc: "Get insights about blood sugar management, symptoms, and lifestyle recommendations.",
  },
  {
    icon: Heart,
    title: "Hypertension",
    desc: "Understand blood pressure readings, risk factors, and evidence-based management strategies.",
  },
  {
    icon: Droplets,
    title: "Cholesterol",
    desc: "Learn about lipid levels, heart health, and dietary modifications for better outcomes.",
  },
];

const Index = () => (
  <div className="min-h-screen flex flex-col">
    <Navbar />

    {/* Hero */}
    <section className="container flex flex-col-reverse lg:flex-row items-center gap-12 py-20">
      <div className="flex-1 space-y-6">
        <h1 className="font-heading text-4xl md:text-5xl font-extrabold leading-tight">
          Your Personal{" "}
          <span className="text-gradient">Health Consultation</span>{" "}
          Assistant
        </h1>
        <p className="text-lg text-muted-foreground max-w-lg leading-relaxed">
          Synergistic AI provides instant, evidence-based guidance for diabetes,
          hypertension, and cholesterol — helping you understand your health
          better.
        </p>
        <div className="flex gap-4 pt-2">
          <Link
            to="/consultation"
            className="inline-flex items-center gap-2 rounded-full bg-primary px-6 py-3 font-semibold text-primary-foreground shadow-lg transition-all hover:shadow-xl hover:brightness-110"
          >
            Start Consultation <ArrowRight className="h-4 w-4" />
          </Link>
          <Link
            to="/about"
            className="inline-flex items-center gap-2 rounded-full border px-6 py-3 font-semibold text-foreground transition-colors hover:bg-accent"
          >
            Learn More
          </Link>
        </div>
      </div>
      <div className="flex-1 flex justify-center">
        <img src={heroImg} alt="Health illustration" width={560} height={315} className="w-full max-w-lg" />
      </div>
    </section>

    {/* Features */}
    <section className="bg-secondary/40 py-20">
      <div className="container">
        <h2 className="font-heading text-2xl md:text-3xl font-bold text-center mb-12">
          Areas of Expertise
        </h2>
        <div className="grid md:grid-cols-3 gap-6">
          {features.map((f) => (
            <div key={f.title} className="bg-card rounded-2xl border p-6 shadow-sm hover:shadow-md transition-shadow">
              <div className="w-12 h-12 rounded-xl bg-accent flex items-center justify-center mb-4">
                <f.icon className="h-6 w-6 text-primary" />
              </div>
              <h3 className="font-heading text-lg font-bold mb-2">{f.title}</h3>
              <p className="text-sm text-muted-foreground leading-relaxed">{f.desc}</p>
            </div>
          ))}
        </div>
      </div>
    </section>

    {/* Disclaimer */}
    <section className="container py-16 text-center max-w-2xl mx-auto">
      <Shield className="h-8 w-8 text-primary mx-auto mb-4" />
      <h2 className="font-heading text-xl font-bold mb-3">Medical Disclaimer</h2>
      <p className="text-sm text-muted-foreground leading-relaxed">
        Synergistic AI is designed for educational and informational purposes only.
        It does not provide medical diagnoses or treatment plans. Always consult a
        qualified healthcare professional for medical advice.
      </p>
    </section>

    {/* Footer */}
    <footer className="border-t py-6 mt-auto">
      <div className="container text-center text-sm text-muted-foreground">
        © 2026 Synergistic AI — Capstone Project. All rights reserved.
      </div>
    </footer>
  </div>
);

export default Index;
