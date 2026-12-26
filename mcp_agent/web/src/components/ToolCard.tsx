import { useState } from 'react'
import { DownOutlined, RightOutlined } from '@ant-design/icons'
import type { ToolKind, ToolNode } from '../types'
import { toJson } from '../lib/format'
import { ArgsTable, KindTag } from './Tags'

interface Props {
  node: ToolNode
  kind: ToolKind
}

export default function ToolCard({ node, kind }: Props) {
  const [open, setOpen] = useState(true)
  const [showData, setShowData] = useState(false)
  const result = node.result

  return (
    <div className={`tcard tcard-tool${result && !result.ok ? ' is-failed' : ''}`}>
      <button type="button" className="tcard-head" onClick={() => setOpen((v) => !v)}>
        <span className="tcard-caret">{open ? <DownOutlined /> : <RightOutlined />}</span>
        <span className="tcard-name mono">{node.name}</span>
        <KindTag kind={kind} />
        <span className="tcard-meta">
          {result ? (
            <>
              <span className={result.ok ? 'state-ok' : 'state-fail'}>
                {result.ok ? '成功' : '失败'}
              </span>
              <span className="mono dim">{result.elapsed_ms} ms</span>
            </>
          ) : (
            <span className="state-running">
              <span className="pulse-dot" /> 执行中…
            </span>
          )}
        </span>
      </button>

      {open && (
        <div className="tcard-body">
          <div className="tcard-label">参数</div>
          <ArgsTable args={node.args} />

          {result && (
            <div className="result-block">
              <div className="tcard-label">结果</div>
              <div className={`result-summary${result.ok ? '' : ' fail'}`}>{result.summary}</div>
              <div className="result-foot">
                <span className="mono dim">elapsed_ms: {result.elapsed_ms}</span>
                <button type="button" className="link-btn" onClick={() => setShowData((v) => !v)}>
                  {showData ? '收起 data' : '展开 data'}
                </button>
              </div>
              {showData && <pre className="json-block">{toJson(result.data)}</pre>}
            </div>
          )}
        </div>
      )}
    </div>
  )
}
