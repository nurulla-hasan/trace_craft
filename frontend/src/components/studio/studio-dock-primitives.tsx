"use client";

import type { ReactNode } from "react";
import { Button } from "@/components/ui/button";

interface DockButtonProps {
  label: string;
  children: ReactNode;
  onClick?: () => void;
  variant?: "ghost" | "outline" | "default" | "secondary" | "destructive";
  size?: "icon" | "icon-lg";
  disabled?: boolean;
  loading?: boolean;
  pressed?: boolean;
  className?: string;
}

export function DockButton({
  label,
  children,
  onClick,
  variant = "ghost",
  size = "icon",
  disabled,
  loading,
  pressed,
  className,
}: DockButtonProps) {
  return (
    <Button
      variant={variant}
      size={size}
      onClick={onClick}
      disabled={disabled}
      loading={loading}
      loadingText=""
      title={label}
      aria-label={label}
      aria-pressed={pressed}
      className={className}
    >
      {children}
    </Button>
  );
}

export function DockDivider() {
  return (
    <span
      aria-hidden="true"
      className="hidden h-6 w-px shrink-0 bg-studio-muted/40 sm:block lg:h-px lg:w-6"
    />
  );
}
