import { Link, useLocation } from "react-router-dom";
import logo from "@/assets/logo.png";

const Navbar = () => {
  const location = useLocation();

  const linkClass = (path: string) =>
    `text-sm font-medium transition-colors hover:text-primary ${
      location.pathname === path
        ? "text-primary border-b-2 border-primary pb-0.5"
        : "text-muted-foreground"
    }`;

  return (
    <nav className="sticky top-0 z-50 border-b bg-card/80 backdrop-blur-md">
      <div className="container flex h-16 items-center justify-between">
        <Link to="/" className="flex items-center gap-2">
          <img src={logo} alt="Synergistic AI" width={36} height={36} />
          <span className="font-heading text-xl font-bold">
            Synergistic <span className="text-gradient">AI</span>
          </span>
        </Link>

        <div className="flex items-center gap-8">
          <Link to="/" className={linkClass("/")}>Home</Link>
          <Link to="/consultation" className={linkClass("/consultation")}>Consultation</Link>
          <Link to="/about" className={linkClass("/about")}>About</Link>
        </div>

        <Link
          to="/consultation"
          className="rounded-full bg-primary px-5 py-2 text-sm font-semibold text-primary-foreground shadow-md transition-all hover:shadow-lg hover:brightness-110"
        >
          Start Consultation
        </Link>
      </div>
    </nav>
  );
};

export default Navbar;
