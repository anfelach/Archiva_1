import ReactMarkdown from "react-markdown";
import logo from "@/assets/logo.png";

interface ChatMessageProps {
  role: "user" | "assistant";
  content: string;
}

const ChatMessage = ({ role, content }: ChatMessageProps) => {
  const isUser = role === "user";

  return (
    <div className={`flex gap-3 animate-fade-in-up ${isUser ? "flex-row-reverse" : ""}`}>
      {/* Avatar */}
      <div className="flex-shrink-0 mt-1">
        {isUser ? (
          <div className="w-9 h-9 rounded-full bg-primary flex items-center justify-center text-primary-foreground font-semibold text-sm">
            You
          </div>
        ) : (
          <div className="w-9 h-9 rounded-full bg-accent flex items-center justify-center">
            <img src={logo} alt="AI" width={22} height={22} />
          </div>
        )}
      </div>

      {/* Message bubble */}
      <div
        className={`min-w-0 max-w-[75%] rounded-2xl px-4 py-3 shadow-sm ${
          isUser
            ? "bg-chat-user text-chat-user-foreground rounded-br-md"
            : "bg-card text-card-foreground rounded-bl-md"
        }`}
      >
        {isUser ? (
          <p className="text-sm leading-relaxed">{content}</p>
        ) : (
          <div className="chat-markdown text-sm overflow-hidden">
            <ReactMarkdown
              components={{
                a: ({ href, children }) => (
                  <a
                    href={href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-primary underline underline-offset-2 break-all hover:opacity-80"
                  >
                    {children}
                  </a>
                ),
              }}
            >
              {content}
            </ReactMarkdown>
          </div>
        )}
      </div>
    </div>
  );
};

export default ChatMessage;
