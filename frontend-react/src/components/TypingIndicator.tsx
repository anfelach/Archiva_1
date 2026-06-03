import logo from "@/assets/logo.png";

const TypingIndicator = () => (
  <div className="flex gap-3 animate-fade-in-up">
    <div className="w-9 h-9 rounded-full bg-accent flex items-center justify-center flex-shrink-0">
      <img src={logo} alt="AI" width={22} height={22} />
    </div>
    <div className="bg-card border rounded-2xl rounded-bl-md px-5 py-4 shadow-sm">
      <div className="flex gap-1.5">
        <span className="typing-dot w-2 h-2 rounded-full bg-muted-foreground/50" />
        <span className="typing-dot w-2 h-2 rounded-full bg-muted-foreground/50" />
        <span className="typing-dot w-2 h-2 rounded-full bg-muted-foreground/50" />
      </div>
    </div>
  </div>
);

export default TypingIndicator;
