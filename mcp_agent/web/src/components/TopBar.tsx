import { Button } from 'antd'
import { AppstoreOutlined, ReloadOutlined } from '@ant-design/icons'
import type { AgentSession } from '../hooks/useAgentSession'

interface Props {
  session: AgentSession
  onOpenTools: () => void
}

const MODE_TEXT: Record<string, string> = {
  detecting: 'CHECKING…',
  live: 'LIVE · 后端已连接',
  mock: 'MOCK · 内置演示',
}

export default function TopBar({ session, onOpenTools }: Props) {
  const mode = session.mode
  return (
    <header className="topbar">
      <div className="brand">
        <span className="brand-mark mono">MCP</span>
        <div className="brand-text">
          <div className="brand-title">企业制度 Agent 控制台</div>
          <div className="brand-sub mono">mcp_agent · 制度检索 + 单据审核</div>
        </div>
      </div>

      <div className="topbar-right">
        <span
          className={`mode-chip is-${mode}`}
          title={session.modeNote || '正在探测后端'}
        >
          <span className="mode-dot" />
          {MODE_TEXT[mode]}
        </span>
        <Button icon={<AppstoreOutlined />} onClick={onOpenTools}>
          查看可用工具
        </Button>
        <Button icon={<ReloadOutlined />} onClick={session.reset}>
          重置会话
        </Button>
      </div>
    </header>
  )
}
