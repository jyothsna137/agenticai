import { Suspense } from "react";
import Chat from "@/components/Chat";

export default function Home() {
  return (
    <Suspense fallback={<div className="h-dvh w-full bg-main" />}>
      <Chat />
    </Suspense>
  );
}
