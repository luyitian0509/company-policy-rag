import { Card, Col, Progress, Row, Space, Statistic, Tag, Typography } from 'antd'
import type { AuditResult } from '../types'
import { DecisionTag, SeverityTag } from './Tags'

const { Text } = Typography

const LEVEL_COLOR: Record<string, string> = {
  high: '#cf1322',
  medium: '#d46b08',
  low: '#1f4e9c',
}

export default function SummaryBar({ result }: { result: AuditResult }) {
  const score = result.risk_score ?? 0
  const confidence =
    result.parse_confidence === null || result.parse_confidence === undefined
      ? null
      : Math.round(result.parse_confidence * 100)
  const highCount = result.violations.filter((v) => v.severity === 'high').length

  return (
    <Card styles={{ body: { padding: '16px 20px' } }}>
      <Row gutter={[16, 16]} align="middle">
        <Col xs={12} md={5}>
          <div style={{ textAlign: 'center' }}>
            <Progress
              type="dashboard"
              size={104}
              percent={Math.min(score, 100)}
              strokeColor={LEVEL_COLOR[result.risk_level ?? 'low']}
              format={() => (
                <span style={{ fontSize: 22, fontWeight: 700 }}>{score}</span>
              )}
            />
            <div>
              <Text type="secondary" style={{ fontSize: 12 }}>
                风险分 / 100
              </Text>
            </div>
          </div>
        </Col>

        <Col xs={12} md={6}>
          <Space direction="vertical" size={8}>
            <div>
              <Text type="secondary" style={{ fontSize: 12 }}>
                风险等级
              </Text>
              <div style={{ marginTop: 4 }}>
                <SeverityTag severity={result.risk_level ?? 'low'} label={result.risk_level_label} />
              </div>
            </div>
            <div>
              <Text type="secondary" style={{ fontSize: 12 }}>
                系统决定
              </Text>
              <div style={{ marginTop: 4 }}>
                <DecisionTag decision={result.decision} label={result.decision_label} />
              </div>
            </div>
          </Space>
        </Col>

        <Col xs={12} md={5}>
          <Statistic
            title="违规条目"
            value={result.violations.length}
            suffix="条"
            valueStyle={{ fontSize: 24, fontWeight: 700 }}
          />
          <Text type="secondary" style={{ fontSize: 12 }}>
            其中高风险 {highCount} 条
          </Text>
        </Col>

        <Col xs={12} md={4}>
          <div>
            <Text type="secondary" style={{ fontSize: 12 }}>
              解析置信度
            </Text>
            <div style={{ marginTop: 6 }}>
              <Progress
                percent={confidence ?? 0}
                size="small"
                status={confidence !== null && confidence < 60 ? 'exception' : 'normal'}
              />
            </div>
            <Text type="secondary" style={{ fontSize: 12 }}>
              {result.missing_fields.length > 0
                ? `缺失字段 ${result.missing_fields.length} 个`
                : '必填字段齐全'}
            </Text>
          </div>
        </Col>

        <Col xs={24} md={4}>
          <Space direction="vertical" size={6}>
            <div>
              <Text type="secondary" style={{ fontSize: 12 }}>
                检索通路
              </Text>
              <div style={{ marginTop: 4 }}>
                <Tag color={result.engine === 'vector' ? 'geekblue' : 'default'} style={{ marginInlineEnd: 0 }}>
                  {result.engine === 'vector' ? '向量检索' : '本地检索'}
                </Tag>
              </div>
            </div>
            <Tag color={result.llm_enabled ? 'purple' : 'default'} style={{ marginInlineEnd: 0 }}>
              {result.llm_enabled ? '模型已启用' : '离线规则模式'}
            </Tag>
          </Space>
        </Col>
      </Row>

      {result.dimension_results.length > 0 && (
        <div style={{ marginTop: 14, paddingTop: 14, borderTop: '1px dashed #e6e9f0' }}>
          <Space size={[8, 8]} wrap>
            <Text type="secondary" style={{ fontSize: 12 }}>
              维度命中：
            </Text>
            {result.dimension_results.map((d) => (
              <Tag
                key={d.dimension}
                color={d.violation_count > 0 ? 'volcano' : 'green'}
                style={{ marginInlineEnd: 0 }}
              >
                {d.dimension_label} · {d.violation_count} 项
              </Tag>
            ))}
            {result.status === 'interrupted' && (
              <Tag color="gold" style={{ marginInlineEnd: 0 }}>
                等待人工复核
              </Tag>
            )}
          </Space>
        </div>
      )}
    </Card>
  )
}
