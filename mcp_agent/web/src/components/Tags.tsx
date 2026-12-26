import type { ToolKind } from '../types'
import { formatValue } from '../lib/format'

const KIND_LABEL: Record<ToolKind, string> = { read: '读', write: '写' }

export function KindTag({ kind }: { kind: ToolKind }) {
  return (
    <span className={`kind-tag kind-${kind}`} title={kind === 'write' ? '写操作：会改动数据' : '读操作：只读查询'}>
      {KIND_LABEL[kind]}
    </span>
  )
}

/** 工具参数以 key-value 表格展示 */
export function ArgsTable({ args }: { args: Record<string, unknown> }) {
  const entries = Object.entries(args ?? {})
  if (entries.length === 0) {
    return <div className="args-empty">（无参数）</div>
  }
  return (
    <table className="kv-table">
      <tbody>
        {entries.map(([key, value]) => (
          <tr key={key}>
            <th>{key}</th>
            <td>{formatValue(value)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
