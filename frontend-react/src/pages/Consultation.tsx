import { useState, useRef, useEffect } from "react";
import Navbar from "@/components/Navbar";
import ChatMessage from "@/components/ChatMessage";
import ChatInput from "@/components/ChatInput";
import TypingIndicator from "@/components/TypingIndicator";
import { getHealthResponse, resetConversation } from "@/lib/healthResponses";
import { Activity, Droplets, Heart, RotateCcw } from "lucide-react";

interface Message {
  role: "user" | "assistant";
  content: string;
}

const INITIAL_MESSAGE: Message = {
  role: "assistant",
  content:
    "Hello! I'm **Synergistic AI**, your health consultation assistant. I specialize in providing information about **diabetes**, **hypertension**, and **cholesterol**.\n\nDescribe your symptoms or ask me a question to get started.",
};

const quickPrompts = [
  { icon: Activity, label: "Diabetes symptoms", message: "What are the common symptoms of diabetes?" },
  { icon: Heart, label: "Blood pressure", message: "What is hypertension and what are the risk factors?" },
  { icon: Droplets, label: "Cholesterol levels", message: "Explain cholesterol levels and what they mean" },
];

const Consultation = () => {
  const [messages, setMessages] = useState<Message[]>([INITIAL_MESSAGE]);
  const [isTyping, setIsTyping] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages, isTyping]);

  const handleSend = async (content: string) => {
    const userMsg: Message = { role: "user", content };
    const updatedMessages = [...messages, userMsg];
    setMessages(updatedMessages);
    setIsTyping(true);

    // Send conversation history (excluding the initial greeting)
    const historyToSend = updatedMessages
      .filter((m) => !(m.role === "assistant" && m.content === INITIAL_MESSAGE.content))
      .map((m) => ({ role: m.role, content: m.content }));

    try {
      const response = await getHealthResponse(content, historyToSend);
      setMessages((prev) => [...prev, { role: "assistant", content: response }]);
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content:
            "Sorry, I couldn't reach the backend. Please make sure the Flask server is running on port 5001.",
        },
      ]);
    } finally {
      setIsTyping(false);
    }
  };

  const handleReset = async () => {
    await resetConversation();
    setMessages([INITIAL_MESSAGE]);
  };

  const showQuickPrompts = messages.length === 1;

  return (
    <div className="flex flex-col h-screen">
      <Navbar />

      {/* Messages area */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto">
        <div className="container max-w-3xl py-6 space-y-5">
          {messages.map((msg, i) => (
            <ChatMessage key={i} role={msg.role} content={msg.content} />
          ))}

          {showQuickPrompts && (
            <div className="flex flex-wrap gap-2 mt-4 animate-fade-in-up">
              {quickPrompts.map((qp) => (
                <button
                  key={qp.label}
                  onClick={() => handleSend(qp.message)}
                  className="flex items-center gap-2 rounded-full border bg-card px-4 py-2 text-sm font-medium text-foreground shadow-sm transition-all hover:border-primary hover:bg-accent"
                >
                  <qp.icon className="h-4 w-4 text-primary" />
                  {qp.label}
                </button>
              ))}
            </div>
          )}

          {isTyping && <TypingIndicator />}
        </div>
      </div>

      {/* Input + Reset */}
      <div className="relative">
        <ChatInput onSend={handleSend} disabled={isTyping} />
        {messages.length > 1 && (
          <button
            onClick={handleReset}
            className="absolute right-4 top-1/2 -translate-y-1/2 flex items-center gap-1 rounded-full border bg-card px-3 py-1.5 text-xs text-muted-foreground shadow-sm hover:border-primary hover:text-foreground transition-all"
          >
            <RotateCcw className="h-3 w-3" />
            New chat
          </button>
        )}
      </div>
    </div>
  );
};

export default Consultation;
