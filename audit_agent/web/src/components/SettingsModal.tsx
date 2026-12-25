import { useEffect, useState } from 'react'
import { Alert, Input, Modal, Typography } from 'antd'
import { getApiKey, setApiKey } from '../api'

const { Text } = Typography

interface Props {
  open: boolean
  onClose: () => void
}

export default function SettingsModal({ open, onClose }: Props) {
  const [value, setValue] = useState('')

  useEffect(() => {
    if (open) setValue(getApiKey())
  }, [open])

  const handleOk = () => {
    setApiKey(value)
    onClose()
  }

  return (
    <Modal
      title="访问设置"
      open={open}
      onOk={handleOk}
      onCancel={onClose}
      okText="保存"
      cancelText="取消"
      destroyOnClose
    >
      <Text type="secondary" style={{ fontSize: 12 }}>
        API Key 保存在浏览器本地，仅当前浏览器生效。
      </Text>
      <Input
        style={{ marginTop: 8 }}
        placeholder="留空表示不鉴权"
        value={value}
        onChange={(e) => setValue(e.target.value)}
      />
      <Alert
        style={{ marginTop: 12 }}
        type="info"
        showIcon
        message="后端需同时设置环境变量 AUDIT_API_KEY，才会校验该值；不设置时后端不做校验。"
      />
    </Modal>
  )
}
