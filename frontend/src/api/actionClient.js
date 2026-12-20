const API_ROOT = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");
const BASE_URL = `${API_ROOT}/api/action`;

export const actionClient = {
    /**
     * @param {Object} queryResponse 
     * @param {Array} assetInfo 
     * @returns {Promise<Object|null>} The actionable observation, or null if none
     */
    extractActionability: async (queryResponse, assetInfo = []) => {
        const response = await fetch(`${BASE_URL}/extract`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                query_response: queryResponse,
                asset_info: assetInfo,
            }),
        });
        
        if (response.status === 404) {
            return null; // No actionable observation detected
        }
        
        if (!response.ok) {
            throw new Error(`Failed to extract actionability: ${response.statusText}`);
        }
        
        return response.json();
    },

    /**
     * @param {Object} observation 
     * @returns {Promise<Object>} The drafted ActionReport
     */
    draftReport: async (observation) => {
        const response = await fetch(`${BASE_URL}/draft`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                observation: observation
            }),
        });
        
        if (!response.ok) {
            throw new Error(`Failed to draft report: ${response.statusText}`);
        }
        
        return response.json();
    },

    /**
     * @param {string} reportId 
     * @returns {Promise<Object>} The ActionReport
     */
    getReport: async (reportId) => {
        const response = await fetch(`${BASE_URL}/reports/${reportId}`);
        if (!response.ok) {
            throw new Error(`Failed to get report: ${response.statusText}`);
        }
        return response.json();
    },

    /**
     * @param {string} reportId 
     * @param {string} reportBody 
     * @param {string} recipientEmail 
     * @returns {Promise<Object>} The updated ActionReport
     */
    updateReport: async (reportId, reportBody, recipientEmail) => {
        const response = await fetch(`${BASE_URL}/reports/${reportId}`, {
            method: 'PUT',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                report_body: reportBody,
                recipient_email: recipientEmail,
            }),
        });
        
        if (!response.ok) {
            throw new Error(`Failed to update report: ${response.statusText}`);
        }
        return response.json();
    },

    /**
     * @param {string} reportId 
     * @returns {Promise<Object>} The approved ActionReport
     */
    approveReport: async (reportId) => {
        const response = await fetch(`${BASE_URL}/reports/${reportId}/approve`, {
            method: 'POST',
        });
        
        if (!response.ok) {
            throw new Error(`Failed to approve report: ${response.statusText}`);
        }
        return response.json();
    },

    /**
     * @param {string} reportId 
     * @returns {Promise<Object>} The ReportSendResponse
     */
    sendReport: async (reportId) => {
        const response = await fetch(`${BASE_URL}/reports/${reportId}/send`, {
            method: 'POST',
        });
        
        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || `Failed to send report: ${response.statusText}`);
        }
        return response.json();
    }
};
