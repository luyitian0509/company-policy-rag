const FLOW = [
  { tag: 'plan', label: '模型先给出计划', desc: '把复杂问题拆成几步，说明接下来要做什么' },
  { tag: 'tool_call', label: '调用 MCP 工具', desc: '检索制度 / 查员工档案 / 比对报销标准' },
  { tag: 'tool_result', label: '工具返回结果', desc: '摘要 + 原始 JSON，可展开核对' },
  { tag: 'approval', label: '写操作等人工确认', desc: '提交单据类动作必须先经你批准' },
  { tag: 'final', label: '汇总成最终回答', desc: '引用命中条款并给出结论' },
]

export default function EmptyTrace() {
  return (
    <div className="empty-trace">
      <div className="empty-title">还没有执行记录</div>
      <p className="empty-desc">
        在左侧提问，例如「杭州住宿标准是多少」。Agent 的每一步思考、工具调用与人工审批都会按顺序出现在这里。
      </p>

      <div className="flow-preview">
        {FLOW.map((item, index) => (
          <div className="flow-step" key={item.tag}>
            <div className="flow-index mono">{String(index + 1).padStart(2, '0')}</div>
            <div className="flow-content">
              <div className="flow-head">
                <code className="flow-tag">{item.tag}</code>
                <span className="flow-label">{item.label}</span>
              </div>
              <div className="flow-desc">{item.desc}</div>
            </div>
          </div>
        ))}
      </div>

      <div className="empty-hint">
        无后端时界面会自动启用内置演示脚本，右上角会标注「演示模式」，流程完全一致。
      </div>
    </div>
  )
}
