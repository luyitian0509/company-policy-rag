import { useState } from 'react'
import ChatPanel from './components/ChatPanel'
import ToolsDrawer from './components/ToolsDrawer'
import TopBar from './components/TopBar'
import TracePanel from './components/TracePanel'
import { useAgentSession } from './hooks/useAgentSession'

export default function App() {
  const session = useAgentSession()
  const [toolsOpen, setToolsOpen] = useState(false)

  return (
    <div className="app-shell">
      <TopBar session={session} onOpenTools={() => setToolsOpen(true)} />
      <main className="app-body">
        <section className="pane pane-chat">
          <ChatPanel session={session} />
        </section>
        <section className="pane pane-trace">
          <TracePanel session={session} />
        </section>
      </main>
      <ToolsDrawer
        open={toolsOpen}
        tools={session.tools}
        loading={session.mode === 'detecting'}
        onClose={() => setToolsOpen(false)}
      />
    </div>
  )
}
