import React, { useState, useEffect } from 'react';
import { actionClient } from '../../api/actionClient';
import { X, Send, Save, CheckCircle2, AlertTriangle, FileText } from 'lucide-react';

export default function ActionReportModal({ observation, onClose, onSent }) {
    const [report, setReport] = useState(null);
    const [status, setStatus] = useState('loading'); // loading, editing, saving, approving, sending, sent, error
    const [error, setError] = useState(null);
    const [body, setBody] = useState('');
    const [recipient, setRecipient] = useState(observation?.suggested_contact || '');
    
    useEffect(() => {
        const draftReport = async () => {
            try {
                const drafted = await actionClient.draftReport(observation);
                setReport(drafted);
                setBody(drafted.report_body);
                setRecipient(drafted.recipient_email || '');
                setStatus('editing');
            } catch (err) {
                setError(err.message);
                setStatus('error');
            }
        };
        draftReport();
    }, [observation]);

    const handleSave = async () => {
        try {
            setStatus('saving');
            const updated = await actionClient.updateReport(report.report_id, body, recipient);
            setReport(updated);
            setStatus('editing');
        } catch (err) {
            setError(err.message);
            setStatus('error');
        }
    };

    const handleApproveAndSend = async () => {
        if (!window.confirm("Are you sure you want to approve and send this report to the authorities?")) {
            return;
        }
        
        try {
            setStatus('approving');
            // First save any unsaved edits
            await actionClient.updateReport(report.report_id, body, recipient);
            // Then approve
            await actionClient.approveReport(report.report_id);
            // Then send
            setStatus('sending');
            const result = await actionClient.sendReport(report.report_id);
            if (result.success) {
                setStatus('sent');
                setTimeout(() => {
                    onSent(result);
                }, 2000);
            } else {
                throw new Error(result.message);
            }
        } catch (err) {
            setError(err.message);
            setStatus('error');
        }
    };

    return (
        <div className="fixed inset-0 bg-black/80 flex items-center justify-center z-50">
            <div className="bg-gray-900 border border-gray-700 rounded-lg p-6 max-w-2xl w-full max-h-[90vh] overflow-y-auto flex flex-col gap-4">
                <div className="flex justify-between items-center border-b border-gray-700 pb-2">
                    <h2 className="text-xl font-bold flex items-center gap-2">
                        <AlertTriangle className="text-red-500" /> Action Report
                    </h2>
                    <button onClick={onClose} className="text-gray-400 hover:text-white">
                        <X size={24} />
                    </button>
                </div>
                
                {status === 'loading' && <p>Drafting report...</p>}
                
                {status === 'error' && (
                    <div className="bg-red-900/50 border border-red-500 p-4 rounded text-red-200">
                        Error: {error}
                        <div className="mt-2 flex gap-2">
                            <button onClick={() => setStatus('editing')} className="px-4 py-1 bg-red-800 hover:bg-red-700 rounded text-sm">
                                Dismiss
                            </button>
                        </div>
                    </div>
                )}
                
                {(status === 'editing' || status === 'saving' || status === 'approving' || status === 'sending') && report && (
                    <div className="flex flex-col gap-4">
                        <div>
                            <label className="block text-sm text-gray-400 mb-1">Recipient Email (Authority)</label>
                            <input 
                                type="email" 
                                value={recipient}
                                onChange={(e) => setRecipient(e.target.value)}
                                className="w-full bg-black border border-gray-700 rounded p-2 text-white focus:outline-none focus:border-blue-500"
                            />
                        </div>
                        
                        <div className="flex-grow">
                            <label className="block text-sm text-gray-400 mb-1">Report Content</label>
                            <textarea 
                                value={body}
                                onChange={(e) => setBody(e.target.value)}
                                className="w-full h-96 bg-black border border-gray-700 rounded p-4 text-gray-200 font-mono text-sm focus:outline-none focus:border-blue-500"
                            />
                        </div>
                        
                        <div className="flex justify-end gap-4 mt-4">
                            <button 
                                onClick={handleSave}
                                disabled={status !== 'editing'}
                                className="flex items-center gap-2 px-4 py-2 bg-gray-800 hover:bg-gray-700 border border-gray-600 rounded text-white disabled:opacity-50"
                            >
                                <Save size={16} /> {status === 'saving' ? 'Saving...' : 'Save Draft'}
                            </button>
                            
                            <button 
                                onClick={handleApproveAndSend}
                                disabled={status !== 'editing'}
                                className="flex items-center gap-2 px-6 py-2 bg-red-600 hover:bg-red-700 rounded text-white disabled:opacity-50"
                            >
                                <Send size={16} /> 
                                {status === 'approving' ? 'Approving...' : status === 'sending' ? 'Sending...' : 'Approve & Send'}
                            </button>
                        </div>
                    </div>
                )}
                
                {status === 'sent' && (
                    <div className="flex flex-col items-center justify-center p-8 gap-4">
                        <CheckCircle2 size={64} className="text-green-500" />
                        <h3 className="text-xl font-bold text-white">Report Sent Successfully</h3>
                        <p className="text-gray-400">The relevant authorities have been notified.</p>
                        <button onClick={onClose} className="mt-4 px-6 py-2 bg-gray-800 hover:bg-gray-700 rounded text-white">
                            Close
                        </button>
                    </div>
                )}
            </div>
        </div>
    );
}
